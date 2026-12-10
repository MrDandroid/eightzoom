"""Supervise V7 at physical resource floors, with native or external table growth."""
import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

GIB = 1 << 30
GEOMETRY = ('ZOOM8_INDEX_GB', 'ZOOM8_ARENA_GB', 'ZOOM8_STORE_GB')


def load_json(path):
    return json.loads(path.read_bytes())


def publish(path, obj):
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '-', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as out:
            json.dump(obj, out, sort_keys=True)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, str(path))
        if os.name == 'posix':
            directory = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def run_lock(run):
    with (run / '.auto-capacity.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            if lock.tell() == 0:
                lock.write(b'\0')
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


def latest_marker(run, config_sha, seed):
    numbered = []
    for item in run.glob('checkpoint-*'):
        suffix = item.name[len('checkpoint-'):]
        if suffix.isdigit():
            if str(int(suffix)) != suffix:
                raise ValueError('ambiguous checkpoint numbering')
            numbered.append((int(suffix), item))
    if not numbered:
        return None
    iteration, path = max(numbered)
    complete = path / 'complete.json'
    if path.is_symlink() or complete.is_symlink() or not complete.is_file():
        raise ValueError('incomplete or redirected newest checkpoint')
    m = load_json(complete)
    if (m.get('rules') != 'zoom8-mixed-depth-v7' or m.get('v7_checkpoint_schema') != 1
            or m.get('iteration') != iteration or m.get('config_sha256') != config_sha
            or m.get('seed') != seed):
        raise ValueError('newest checkpoint identity mismatch')
    raw = path / 'blueprint.bin'
    encoded = path / 'blueprint.bin.zst'
    if m.get('checkpoint_encoding') not in (None, 'zstd-1'):
        raise ValueError('unsupported checkpoint encoding')
    payload, unused = (encoded, raw) if m.get('checkpoint_encoding') else (raw, encoded)
    files = [(payload, 'checkpoint_sha256'), (path / 'preflop-fill.bin', 'preflop_fill_sha256'),
             (path / 'v7-street-stats.bin', 'street_stats_sha256')]
    if m.get('snapshot_sha256') is not None:
        files.append((path / 'snapshots.sum', 'snapshot_sha256'))
    if unused.exists() or unused.is_symlink():
        raise ValueError('ambiguous checkpoint payload')
    for file, key in files:
        digest = m.get(key)
        if (file.is_symlink() or not file.is_file() or not isinstance(digest, str)
                or len(digest) != 64 or any(ch not in '0123456789abcdef' for ch in digest)):
            raise ValueError('incomplete checkpoint payload: ' + file.name)
    payload_bytes = (m['checkpoint_storage_bytes'] if m.get('checkpoint_encoding') else
                     24 + 18*m['infosets'] + 4*m['slots'])
    if payload.stat().st_size != payload_bytes:
        raise ValueError('truncated checkpoint')
    return m


def cgroup_available(host_available, memberships, mounts):
    """Headroom at all visible memory-controller ancestors on v1 or v2."""
    available = host_available
    controllers = {}
    for entry in memberships:
        _, names, location = entry.split(':', 2)
        if not names or 'memory' in names.split(','):
            controllers['cgroup2' if not names else 'cgroup'] = PurePosixPath(location)
    def unescape(value):
        return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)),value)
    for line in mounts:
        left, _, right = line.partition(' - ')
        filesystem, _, options = right.split()[:3]
        location = controllers.get(filesystem)
        if location is None or (filesystem == 'cgroup' and 'memory' not in options.split(',')):
            continue
        parent, mounted_at = [unescape(s) for s in left.split()[3:5]]
        mount = Path(mounted_at)
        try:
            relative = location.relative_to(PurePosixPath(parent))
        except ValueError:
            # A cgroup namespace can report / or /child relative to a
            # delegated subtree whose host root in mountinfo is /a/b/service.
            relative = location.relative_to('/')
        group = mount if '..' in relative.parts else mount.joinpath(*relative.parts)
        if not group.is_dir():
            continue
        if filesystem == 'cgroup2':
            limit_file, use_file = 'memory.max', 'memory.current'
        else:
            limit_file, use_file = 'memory.limit_in_bytes', 'memory.usage_in_bytes'
        while True:
            limit_path = group / limit_file
            if limit_path.is_file():
                limit = limit_path.read_text().strip()
                if limit != 'max':
                    available = min(available, max(0, int(limit)-int((group/use_file).read_text())))
            if group == mount:
                break
            group = group.parent
    return available


def resources(run):
    if os.name == 'nt':
        class MemStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32)] + [
                (k, ctypes.c_uint64) for k in ('physical', 'available', 'page', 'availpage',
                                               'virtual', 'availvirtual', 'extended')]
        status = MemStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError('failed to read available RAM')
        ram = status.available
    else:
        ram = int(next(x for x in Path('/proc/meminfo').read_text().splitlines()
                       if x.startswith('MemAvailable:')).split()[1]) * 1024
        ram = cgroup_available(ram, Path('/proc/self/cgroup').read_text().splitlines(),
                              Path('/proc/self/mountinfo').read_text().splitlines())
    return ram, shutil.disk_usage(str(run)).free


def floor_reason(measured, floors):
    if measured[0] <= floors[0]:
        return 'available_memory_floor'
    if measured[1] <= floors[1]:
        return 'free_disk_floor'
    return None


def snapshot_restore_bytes(run, snapshot, expected_count):
    size = snapshot.stat().st_size
    with snapshot.open('rb') as src:
        header = src.read(16)
    if len(header) != 16 or header[:8] not in (b'PLSA1\0\0\0', b'PLSA2\0\0\0'):
        raise ValueError('invalid average snapshot header')
    count = int.from_bytes(header[8:16], 'little')
    header_bytes = 24 + 8*count
    width = 2 if header.startswith(b'PLSA1') else 8
    if count != expected_count or size < header_bytes or (size-header_bytes) % width:
        raise ValueError('inconsistent average snapshot length/count')
    # Native restores link the frozen inode into .snapshot-work-N. Verify link
    # support on the actual inode without reading or copying a large payload.
    dev = run.stat().st_dev
    if any(d.is_symlink() or d.stat().st_dev != dev for d in run.glob('.snapshot-work-*')):
        return size
    probe = run / '.auto-capacity-snapshot-link'
    try:
        if probe.is_symlink():
            return size
        if probe.exists():
            # An interruption between link/unlink can leave this exact inode.
            if not probe.samefile(snapshot):
                return size
        else:
            os.link(str(snapshot), str(probe))
        probe.unlink()
    except OSError:
        return size
    # Wide snapshots may first create a compact private copy. On overflow
    # that file is removed before the native hard-link fallback.
    return 0 if width == 2 else header_bytes + 2*((size-header_bytes)//8)


def checked_command(argv, run, target):
    if (len(argv) < 4 or argv[-3] != 'train-v7-timed' or Path(argv[-2]).resolve() != run
            or argv[-1] != str(target)):
        raise ValueError('expected trainer command ending in train-v7-timed RUN TARGET')
    return argv


def child_run(cmd, env, lock, manual, requested, floors, update, inherited_fd):
    run = Path(cmd[-2]).resolve()
    finished = threading.Event()
    halt = []
    peak = [0]
    # Keep ordinary operators' stop path directly visible to native code.
    # A physical floor or SIGTERM also requests a cooperative stop via that file.
    def request(reason):
        if not halt:
            halt.append(reason)
        manual.touch(exist_ok=True)

    def watch(pid):
        while not finished.is_set():
            try:
                if requested.is_set():
                    request('stop_file')
                elif not manual.exists():
                    reason = floor_reason(resources(run), floors)
                    if reason:
                        request(reason)
                if sys.platform.startswith('linux'):
                    try:
                        lines = Path('/proc/{}/status'.format(pid)).read_text().splitlines()
                        for line in lines:
                            if line.startswith('VmHWM:'):
                                peak[0] = max(peak[0], int(line.split()[1]) * 1024)
                                break
                    except (FileNotFoundError, ProcessLookupError, PermissionError):
                        pass
            except (OSError, ValueError, StopIteration) as error:
                request('resource_meter_error: ' + str(error))
            finished.wait(1)
    extra = {}
    if os.name == 'posix':
        extra.update(pass_fds=tuple(x for x in (lock.fileno(), inherited_fd) if x is not None),
                     start_new_session=True)
    elif os.name == 'nt':
        extra['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, **extra)
    final = None
    monitor = threading.Thread(target=watch, args=(proc.pid,))
    monitor.daemon = True
    monitor.start()
    try:
        update('running', pid=proc.pid)
        for line in proc.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            # Only the final native line may authorize a restart.
            try:
                final = json.loads(line)
            except ValueError:
                final = None
        code = proc.wait()
    finally:
        if proc.poll() is None:
            request('supervisor_error')
            # Native progress may exceed the kernel pipe buffer while reaching
            # the next safe save (e.g. the caller's stdout disappeared).
            while proc.stdout.read(64*1024):
                pass
            proc.wait()
        finished.set()
        monitor.join()
        proc.stdout.close()
    return code, final, halt[0] if halt else None, peak[0]


def supervise(args, run, cmd, lock, requested):
    from capacity_plan import growth_plan
    config_path = run / 'config.json'
    raw = config_path.read_bytes()
    cfg = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    if not (0 < args.target <= cfg['planned_iterations']):
        raise ValueError('target outside frozen training horizon')
    env = dict(os.environ)
    mode = env.get('ZOOM8_ONLINE_GROWTH', '0')
    if mode not in ('0', '1'):
        raise ValueError('ZOOM8_ONLINE_GROWTH must be 0 or 1')
    online = mode == '1'
    manual = Path(env.get('ZOOM8_STOP_FILE') or (run / 'stop.request')).resolve()
    env['ZOOM8_STOP_FILE'] = str(manual)
    floors = (int(args.ram_floor_gib * GIB), int(args.disk_floor_gib * GIB))
    path = run / '.auto-capacity.json'
    journal = run / '.auto-capacity.jsonl'
    if path.exists():
        state = load_json(path)
        if state.get('config_sha256') != sha or state.get('target') != args.target:
            raise ValueError('supervisor state identity mismatch')
        if any(key not in GEOMETRY for key in state['geometry']):
            raise ValueError('invalid persisted geometry')
        if not online:
            env.update(state['geometry'])
    else:
        state = dict(config_sha256=sha, target=args.target, geometry={},
                     last_planned_iteration=None, iteration=0, growths=0)
    receipt = load_json(args.receipt) if args.receipt else None
    if receipt is not None and (receipt.get('target') != args.target or receipt.get('config_sha256') != sha):
        raise ValueError('launcher receipt identity mismatch')
    state['online_growth'] = online
    if online:
        # The native process sizes its initial table from live checkpoint rows
        # and keeps growing it in place. A previous supervisor's address-space
        # budget must not be applied to this child or republished in its receipt.
        state['geometry'] = {}
        if receipt is not None:
            receipt['environment']['ZOOM8_ONLINE_GROWTH'] = '1'
        for key in GEOMETRY:
            env.pop(key, None)
            if receipt is not None:
                receipt['environment'].pop(key, None)

    def update(phase, reason=None, pid=None, **extra):
        state.update(phase=phase, reason=reason, pid=pid, supervisor_pid=os.getpid(), updated=time.time())
        publish(path, state)
        if receipt is not None:
            receipt.update(pid=pid, supervisor_pid=os.getpid(), phase=phase, reason=reason,
                           capacity_growths=state['growths'])
            receipt['environment'].update(state['geometry'])
            publish(args.receipt, receipt)
        with journal.open('a') as log:
            json.dump(dict(state, **extra), log, separators=(',', ':'))
            log.write('\n')
            log.flush()
            os.fsync(log.fileno())

    def stopped(reason, status=0):
        update('stopped', reason)
        print(json.dumps(dict(auto_capacity_stop=reason, iteration=state['iteration'],
                              growths=state['growths'])), flush=True)
        return status

    try:
        peak = 0
        first = True
        boundary_from_child = None
        while True:
            if requested.is_set() or manual.exists():
                try:
                    current = latest_marker(run, sha, cfg['seed'])
                    if current:
                        state['iteration'] = current['iteration']
                except (OSError, ValueError, KeyError) as error:
                    state['checkpoint_status'] = str(error)
                return stopped('stop_file')
            marker = latest_marker(run, sha, cfg['seed'])
            here = marker['iteration'] if marker else 0
            if (here < state['iteration'] or here > args.target or
                    boundary_from_child is not None and here != boundary_from_child):
                raise ValueError('checkpoint frontier disagrees with completed work')
            state['iteration'] = here
            if here == args.target:
                return stopped('target')
            if hashlib.sha256(config_path.read_bytes()).hexdigest() != sha:
                raise ValueError('frozen configuration changed')
            meters = resources(run)
            reason = floor_reason(meters, floors)
            if reason:
                return stopped(reason)
            blocked = marker and marker.get('checkpoint_reason') == 'capacity_checkpoint'
            if online and marker and (marker.get('full') is not False or marker.get('collisions') != 0):
                raise ValueError('unsafe checkpoint for online growth')
            # A supervisor may have exited after persisting a plan but before
            # restoring its child. Re-measure today's headroom on every launch.
            needs_growth = boundary_from_child is not None or (first and blocked)
            if needs_growth:
                if (not marker or (not first and state['last_planned_iteration'] == here)
                        or not marker.get('capacity_guard', {}).get('stop_before_next_batch')
                        or marker.get('full') or marker.get('collisions') != 0):
                    raise ValueError('capacity retry made no progress or checkpoint is unsafe')
            if needs_growth and not online:
                head = run / ('checkpoint-' + str(here))
                marker['_growth_fill_bytes'] = (head / 'preflop-fill.bin').stat().st_size
                snapshot = head / 'snapshots.sum'
                if marker.get('snapshot_sha256'):
                    marker['_growth_restore_copy_bytes'] = snapshot_restore_bytes(
                        run, snapshot, marker['snapshot_count'])
                if peak:
                    marker['_growth_observed_peak_bytes'] = peak
                # The native filesystem-specific routine verifies exclusive, reclaimable extents.
                credit = 0
                probe = subprocess.run([cmd[-4], 'v7-reclaimable-bytes', str(run), str(head)],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                if probe.returncode == 0 and probe.stdout.strip().isdigit():
                    credit = int(probe.stdout.strip())
                meters = resources(run)
                previous_geometry = dict(zip(GEOMETRY, (str(marker['runtime_index_gb']),
                                       str(marker['runtime_arena_gb']), str(marker['runtime_store_budget_gb']))))
                plan = growth_plan(marker, dict(env, **previous_geometry), meters[0], meters[1], credit,
                                   ram_floor=floors[0], disk_floor=floors[1])
                if requested.is_set() or manual.exists():
                    return stopped('stop_file')
                if not plan['ok']:
                    update('growth_blocked', plan['reason'], plan=plan)
                    return stopped(plan['reason'], 1 if plan['reason'] == 'invalid_capacity_evidence' else 0)
                edits = plan['environment']
                if not edits or any(k not in GEOMETRY for k in edits):
                    raise ValueError('unexpected growth plan settings')
                old = (marker['runtime_index_gb'], marker['runtime_arena_gb'])
                new = [float(edits.get(k, v)) for k, v in zip(GEOMETRY, old)]
                if any(not math.isfinite(v) or v < old[i] for i, v in enumerate(new)) or new == list(old):
                    raise ValueError('growth plan failed to increase table geometry')
                state['geometry'] = dict(previous_geometry, **edits)
                if state['last_planned_iteration'] != here:
                    state['growths'] += 1
                state['last_planned_iteration'] = here
                env.update(state['geometry'])
                update('growth_planned', plan=plan)
            elif first and marker and not online:
                # A native checkpoint also owns the last table geometry when
                # taking over an already-running run for the first time.
                state['geometry'] = dict(zip(GEOMETRY, (str(marker['runtime_index_gb']),
                                       str(marker['runtime_arena_gb']), str(marker['runtime_store_budget_gb']))))
                env.update(state['geometry'])
            if requested.is_set() or manual.exists():
                return stopped('stop_file')
            first = False
            code, end, halt, peak = child_run(cmd, env, lock, manual, requested, floors, update, args.launch_lock_fd)
            update('child_exited', exit_code=code, peak_rss_bytes=peak)
            if code:
                return stopped('child_exit_{}'.format(code), 1)
            if not isinstance(end, dict) or not isinstance(end.get('reason'), str):
                raise ValueError('missing native terminal record')
            if halt or requested.is_set() or manual.exists():
                current = latest_marker(run, sha, cfg['seed'])
                state['iteration'] = current['iteration'] if current else 0
                return stopped(halt or 'stop_file')
            reason = end['reason']
            if reason != 'capacity_checkpoint':
                if end.get('finished_at') is not None:
                    current = latest_marker(run, sha, cfg['seed'])
                    state['iteration'] = current['iteration'] if current else 0
                    if end['finished_at'] != state['iteration']:
                        raise ValueError('native terminal iteration disagrees with checkpoint')
                if reason == 'target' and state['iteration'] != args.target:
                    raise ValueError('uncommitted target')
                return stopped(reason)
            boundary_from_child = end.get('finished_at')
            if (end.get('target') != args.target or end.get('resumable') is not True
                    or end.get('resource_halt') is not False or end.get('store_full') is not False
                    or end.get('capacity_stop_at') not in ('preflight', 'batch_boundary')
                    or type(boundary_from_child) != int or boundary_from_child < here
                    or boundary_from_child >= args.target
                    or (boundary_from_child > here and end.get('checkpoint_written_this_run') is not True)):
                raise ValueError('invalid capacity terminal record')
            if online:
                # A native capacity stop is final for this invocation. An
                # external geometry retry would reload the entire model.
                current = latest_marker(run, sha, cfg['seed'])
                if current is None or current['iteration'] != boundary_from_child:
                    raise ValueError('native terminal iteration disagrees with checkpoint')
                state['iteration'] = current['iteration']
                return stopped(reason)
    except Exception as error:
        stopped('supervisor_error: ' + str(error), 1)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--target', type=int, required=True)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--launch-lock-fd', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--ram-floor-gib', type=float, default=4 if os.name == 'nt' else 64)
    parser.add_argument('--disk-floor-gib', type=float, default=50)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if any(not math.isfinite(x) or x <= 0 for x in (args.ram_floor_gib, args.disk_floor_gib)):
        parser.error('resource floors must be positive')
    run = args.run.resolve()
    cmd = checked_command(args.command[1:] if args.command[:1] == ['--'] else args.command, run, args.target)
    requested = threading.Event()
    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {s: signal.getsignal(s) for s in signals}
    for s in signals:
        signal.signal(s, lambda *_: requested.set())
    try:
        with run_lock(run) as lock:
            return supervise(args, run, cmd, lock, requested)
    finally:
        for s in signals:
            signal.signal(s, previous[s])


if __name__ == '__main__':
    sys.exit(main())
