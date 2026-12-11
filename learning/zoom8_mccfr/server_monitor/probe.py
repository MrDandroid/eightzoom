"""Read-only Linux sampler. Send 'sample' on stdin for one JSON line on stdout."""
from collections import deque
import json
import os
from pathlib import Path
import re
import sys
import time


LOG_BYTES = 32768
META_BYTES = 65536
FIELDS = ('iteration target seed workers max_workers runtime_batch elapsed_s ips ips_5m '
          'growth_iteration growth_seconds growth_splits growth_generations cpu_pct process_cpu_pct '
          'rss_bytes mem_available_bytes mem_total_bytes mem_used_bytes disk_free_bytes '
          'disk_total_bytes disk_used_bytes checkpoint_iteration restore_bytes restore_total_bytes probe_rss_bytes').split()


def number(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)


def read_small(path, limit=META_BYTES):
    with path.open('rb') as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError('metadata exceeds limit')
    return data


class LogTail:
    """Bound startup and catch-up reads, retaining only a possible partial line."""

    def __init__(self):
        self.identity = None
        self.offset = 0
        self.partial = b''
        self.skip_fragment = False

    def rows(self, path, started):
        try:
            with path.open('rb') as f:
                stat = os.fstat(f.fileno())
                identity = (stat.st_dev, stat.st_ino)
                initial = identity != self.identity or stat.st_size < self.offset
                if initial:
                    self.__init__()
                    self.identity = identity
                if stat.st_mtime < started:
                    self.offset = stat.st_size
                    self.partial = b''
                    return
                if stat.st_size == self.offset:
                    return
                if stat.st_size - self.offset > LOG_BYTES:
                    self.offset = stat.st_size - LOG_BYTES
                    self.partial = b''
                    self.skip_fragment = True
                f.seek(self.offset)
                data = f.read(min(LOG_BYTES, stat.st_size - self.offset))
                self.offset += len(data)
        except OSError:
            return
        lines = (self.partial + data).split(b'\n')
        self.partial = lines.pop()
        if self.skip_fragment:
            if not lines:
                self.partial = b''
                return
            del lines[0]
            self.skip_fragment = False
        if len(self.partial) > LOG_BYTES:
            self.partial = b''
            self.skip_fragment = True
        elif initial and self.partial:
            # Its first new write may be partial. The preceding complete rows
            # can all belong to the previous child sharing this append-only log.
            return
        for line in lines:
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if isinstance(row, dict):
                yield row


class Probe:
    def __init__(self, name, base='/data/eightzoom-v7', proc='/proc', ticks=None, page_size=None):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
            raise ValueError('invalid run name')
        self.base = Path(base)
        self.logs = self.base / 'logs'
        self.proc = Path(proc)
        self.ticks = ticks or os.sysconf('SC_CLK_TCK')
        self.page_size = page_size or os.sysconf('SC_PAGE_SIZE')
        self.json_cache = {}
        self.follow_latest = name == 'latest'
        self.discovery_stamp = None
        self.select_run(name)

    def select_run(self, name):
        self.name = name
        self.run = self.base / 'runs' / name
        self.root_stamp = None
        self.checkpoints = []
        self.identity = None
        self.last_cpu = None
        self.rate_samples = deque()
        self.log = LogTail()
        self.phase = 'unknown'
        self.iteration = self.workers = None
        self.runtime_batch = None
        self.growth = {}

    def discover(self):
        # Receipts are published by atomic rename. Appending to a training log
        # does not change the directory stamp, so normal polls do not scan it.
        try:
            stamp = self.logs.stat().st_mtime_ns
            if self.discovery_stamp == stamp:
                return
            newest = (0, '')
            for p in self.logs.glob('*.launch.json'):
                r = self.metadata(p)
                name = r.get('name')
                if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name)
                        or p.name != name + '.launch.json'):
                    continue
                cmd = r.get('command')
                if (not isinstance(cmd, list) or len(cmd) < 4 or not isinstance(cmd[-4], str)
                        or Path(cmd[-4]).name != 'zoom8_mccfr'
                        or cmd[-3:] != ['train-v7-timed', str(self.base/'runs'/name), str(r.get('target'))]):
                    continue
                when = r.get('updated', r.get('started'))
                if isinstance(when, (int, float)):
                    newest = max(newest, (when, name))
            if newest[1] and newest[1] != self.name:
                self.select_run(newest[1])
            self.discovery_stamp = stamp
        except OSError:
            return

    def metadata(self, path):
        try:
            stat = path.stat()
            stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            old = self.json_cache.get(path)
            if old and old[0] == stamp:
                return old[1]
            obj = json.loads(read_small(path))
            if isinstance(obj, dict):
                self.json_cache[path] = (stamp, obj)
                return obj
        except (OSError, ValueError):
            pass
        self.json_cache.pop(path, None)
        return {}

    def checkpoint(self, seed, digest):
        try:
            stamp = self.run.stat().st_mtime_ns
            if stamp != self.root_stamp:
                entries = []
                for path in self.run.iterdir():
                    match = re.fullmatch(r'checkpoint-([0-9]+)', path.name)
                    if match and not path.is_symlink():
                        entries.append((int(match.group(1)), path / 'complete.json'))
                self.checkpoints = sorted(entries, reverse=True)
                self.root_stamp = stamp
            for iteration, path in self.checkpoints:
                marker = self.metadata(path)
                if (seed is not None and digest and marker.get('iteration') == iteration
                        and marker.get('seed') == seed and marker.get('config_sha256') == digest):
                    return iteration
        except OSError:
            pass

    def child(self, receipt):
        pid = number(receipt.get('pid'))
        if not pid or receipt.get('phase') != 'running':
            return None
        directory = self.proc / str(pid)
        try:
            cmd = read_small(directory / 'cmdline', 8192).rstrip(b'\0').split(b'\0')
            expected = [b'train-v7-timed', os.fsencode(str(self.run)), str(receipt.get('target')).encode()]
            if not cmd or os.path.basename(cmd[0]) != b'zoom8_mccfr' or cmd[1:] != expected:
                return None
            # comm may contain spaces and even ')'. Fields after its last ')' start at 3.
            fields = read_small(directory / 'stat', 4096).rsplit(b')', 1)[1].split()
            if fields[0] in (b'Z', b'X', b'x') or int(fields[1]) != receipt.get('supervisor_pid'):
                return None
            start = int(fields[19])
            uptime = float(read_small(self.proc / 'uptime', 256).split()[0])
            return ((pid, start), int(fields[11]) + int(fields[12]),
                    max(0, int(fields[21])) * self.page_size, max(0., uptime - start / self.ticks))
        except (OSError, IndexError, ValueError):
            return None

    def host(self, sample, child_ticks):
        try:
            with (self.proc / 'stat').open('rb') as f:
                fields = f.readline(1024).split()
            # guest and guest_nice are already accounted for in user and nice.
            values = list(map(int, fields[1:9]))
            total, idle = sum(values), values[3] + values[4]
            if self.last_cpu:
                previous, previous_idle, previous_child = self.last_cpu
                dt = total - previous
                if dt > 0:
                    sample['cpu_pct'] = 100 * (1 - min(1., max(0., (idle - previous_idle) / dt)))
                    if child_ticks is not None and previous_child is not None and child_ticks >= previous_child:
                        sample['process_cpu_pct'] = min(100., 100 * (child_ticks - previous_child) / dt)
            self.last_cpu = (total, idle, child_ticks)
        except (OSError, IndexError, ValueError):
            self.last_cpu = None
        try:
            for line in read_small(self.proc / 'meminfo').splitlines():
                key, _, value = line.partition(b':')
                if key in (b'MemAvailable', b'MemTotal'):
                    field = 'mem_available_bytes' if key == b'MemAvailable' else 'mem_total_bytes'
                    sample[field] = int(value.split()[0]) * 1024
            if sample['mem_available_bytes'] is not None and sample['mem_total_bytes'] is not None:
                sample['mem_used_bytes'] = sample['mem_total_bytes'] - sample['mem_available_bytes']
        except (OSError, ValueError, IndexError):
            pass
        try:
            fs = os.statvfs(str(self.run))
            sample.update(disk_free_bytes=fs.f_bavail * fs.f_frsize, disk_total_bytes=fs.f_blocks * fs.f_frsize,
                          disk_used_bytes=(fs.f_blocks - fs.f_bfree) * fs.f_frsize)
        except (OSError, AttributeError):
            pass

    def restore_position(self, sample, pid, checkpoint):
        if checkpoint is None:
            return
        directory = self.proc / str(pid)
        head = self.run / ('checkpoint-%d' % checkpoint)
        try:
            # A restore can read several files in sequence. Report the current file's
            # offset and size without opening any checkpoint payload or walking processes.
            with os.scandir(str(directory / 'fd')) as entries:
                for i, entry in enumerate(entries):
                    if i >= 96:
                        break
                    try:
                        path = Path(os.readlink(entry.path))
                        if path.parent != head:
                            continue
                        size = path.stat().st_size
                        info = read_small(directory / 'fdinfo' / entry.name, 4096)
                        for line in info.splitlines():
                            if line.startswith(b'pos:') and size > 0:
                                pos = int(line.split()[1])
                                if 0 <= pos <= size:
                                    sample.update(restore_bytes=pos, restore_total_bytes=size)
                                    return
                    except (OSError, ValueError, IndexError):
                        continue
        except OSError:
            pass

    def observe(self, event):
        stage = event.get('phase')
        progress = number(event.get('progress'))
        batch = number(event.get('runtime_batch'))
        if batch:
            self.runtime_batch = batch
        if stage == 'online_growth' and progress is not None:
            self.growth = dict(growth_iteration=progress,
                               growth_seconds=event.get('joined_growth_seconds', event.get('seconds')),
                               growth_splits=number(event.get('splits')),
                               growth_generations=number(event.get('generations')))
            self.iteration = progress
            self.phase = 'training'
            return
        if stage in ('checkpoint_stage', 'saving') and progress is not None:
            self.phase = 'training' if event.get('step') == 'finished' else 'saving'
            self.workers = None
            self.rate_samples.clear()
        elif stage == 'restored' and progress is not None:
            self.phase = 'training'
            self.workers = None
            self.rate_samples.clear()
        elif event.get('checkpointed') is False and progress is not None:
            self.phase = 'training'
            self.workers = number(event.get('active_workers'))
        elif 'finished_at' in event or 'auto_capacity_stop' in event:
            self.phase = 'stopped'
            self.workers = None
            last = number(event.get('finished_at', event.get('iteration')))
            if last is not None:
                self.iteration = max(self.iteration or 0, last)
            self.rate_samples.clear()
            return
        else:
            return
        self.iteration = progress

    def sample(self):
        begin = time.process_time()
        now, wall = time.monotonic(), time.time()
        if self.follow_latest:
            self.discover()
        sample = dict.fromkeys(FIELDS)
        sample['run'] = self.name
        receipt = self.metadata(self.logs / (self.name + '.launch.json'))
        if receipt.get('name') != self.name:
            receipt = {}
        cfg = self.metadata(self.run / 'config.json')
        seed = number(cfg.get('seed'))
        latest = self.checkpoint(seed, receipt.get('config_sha256'))
        sample.update(sampled_at=wall, seed=seed, target=number(receipt.get('target')), checkpoint_iteration=latest,
                      max_workers=number(receipt.get('environment', {}).get('ZOOM8_THREADS')))
        child = self.child(receipt)
        identity = child[0] if child else None
        if self.identity != identity:
            self.last_cpu = None
            self.rate_samples.clear()
            self.log = LogTail()
            self.workers = self.iteration = None
            self.runtime_batch = None
            self.growth = {}
            self.phase = 'starting'
            self.identity = identity
            if child:
                state = self.metadata(self.run / '.auto-capacity.json')
                self.started = wall - child[3]
                if state.get('pid') == identity[0] and state.get('supervisor_pid') == receipt.get('supervisor_pid'):
                    updated = state.get('updated')
                    if isinstance(updated, (int, float)):
                        self.started = max(self.started, updated)
                if latest is not None:
                    self.phase, self.iteration = 'restoring', latest
        self.host(sample, child[1] if child else None)
        if child:
            sample.update(rss_bytes=child[2], elapsed_s=child[3])
            for event in self.log.rows(self.logs / (self.name + '.jsonl'), self.started):
                self.observe(event)
            sample.update(phase=self.phase, iteration=self.iteration, workers=self.workers, runtime_batch=self.runtime_batch)
            sample.update(self.growth)
            if self.phase == 'restoring':
                self.restore_position(sample, identity[0], latest)
            if self.phase == 'training' and self.iteration is not None:
                if self.rate_samples and self.iteration < self.rate_samples[-1][1]:
                    self.rate_samples.clear()
                self.rate_samples.append((now, self.iteration))
                while len(self.rate_samples) > 1 and self.rate_samples[1][0] <= now - 300.:
                    self.rate_samples.popleft()
                oldest_t, oldest_i = self.rate_samples[0]
                if now - oldest_t >= 300.:
                    sample['ips_5m'] = (self.iteration - oldest_i) / (now - oldest_t)
                short_t, short_i = next((p for p in reversed(self.rate_samples) if p[0] <= now - 30),
                                        self.rate_samples[0])
                if now > short_t:
                    sample['ips'] = (self.iteration - short_i) / (now - short_t)
        else:
            phase = receipt.get('phase')
            if phase in ('starting', 'child_exited', 'growth_planned'):
                phase = 'starting'
            elif phase in ('stopped', 'launch_failed', 'running', 'failed', 'growth_blocked'):
                phase = 'stopped'
            else:
                phase = 'unknown'
            if phase == 'stopped' and receipt.get('phase') == 'stopped':
                # A forced stop may leave progress newer than the last completed save.
                started = receipt.get('started') or 0
                for event in self.log.rows(self.logs / (self.name + '.jsonl'), started):
                    self.observe(event)
            sample.update(phase=phase, iteration=self.iteration if phase == 'stopped' and self.iteration is not None else latest)
        try:
            resident = int(read_small(self.proc / 'self' / 'statm', 256).split()[1])
            sample['probe_rss_bytes'] = resident * self.page_size
        except (OSError, IndexError, ValueError):
            pass
        sample['probe_cpu_ms'] = (time.process_time() - begin) * 1000
        return sample


if __name__ == '__main__':
    probe = Probe(sys.argv[1])
    for request in sys.stdin:
        if request.strip() == 'sample':
            print(json.dumps(probe.sample(), separators=(',', ':')), flush=True)
