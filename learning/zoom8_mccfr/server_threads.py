"""Server-local fresh launch for the measured V7 host. Defaults to inspection only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def cpu_ids(n, single_socket=False):
    if not isinstance(single_socket, bool) or (single_socket and n != 112):
        raise ValueError("single socket placement requires 112 workers")
    if single_socket:
        return list(range(56)) + list(range(112, 168))
    if n not in (112, 168, 224):
        raise ValueError("unsupported worker count")
    return [i for i in range(224) if i < 112 or n == 224 or (n == 168 and i % 14 < 7)]


def settings(original, run, workers, pre, parallel=False, ledger=False, adaptive=False, combine=False):
    cpu_ids(workers)
    if not isinstance(adaptive, bool) or (adaptive and workers != 224):
        raise ValueError("automatic socket comparison requires the full host")
    if not isinstance(combine, bool) or (combine and not parallel):
        raise ValueError("combined reservations require parallel claims")
    if not isinstance(ledger, bool):
        raise ValueError("ledger option must be boolean")
    if not 0 <= pre <= 32:
        raise ValueError("invalid preparation pool")
    return dict(original, ZOOM8_THREADS=str(workers), RAYON_NUM_THREADS=str(workers),
                ZOOM8_COMBINE_CLAIMS='1' if combine else '0',
                ZOOM8_AUTO_SOCKET='1' if adaptive else '0',
                ZOOM8_PARALLEL_LEDGER='1' if ledger else '0',
                ZOOM8_FAST_CLAIMS='1' if parallel else '0',
                ZOOM8_PRETOUCH_THREADS=str(pre), ZOOM8_STOP_FILE=str(run / 'stop.request'))


def fresh_path(base, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError("choose a new run name")
    run = base / 'runs' / name
    if run.exists() or run.is_symlink() or run.resolve() != run:
        raise ValueError("refusing to reuse an existing or redirected run")
    return run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit_config(template, destination, expected_sha, target, binary, buckets):
    raw = template.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise RuntimeError('template configuration changed')
    original = json.loads(raw)
    if target == original['planned_iterations']:
        destination.write_bytes(raw)
    else:
        # Only the native initializer owns horizon-dependent schedule formulas.
        # The old configuration may spell its bucket path differently; trained
        # inputs are checked by their recorded content digests.
        generated = destination.with_suffix('.native.json')
        subprocess.run([str(binary), 'init-mixed-v7', str(generated), buckets,
                        str(original['seed']), str(target), str(original['threads']),
                        str(original['memory_gb'])], check=True)
        candidate = json.loads(generated.read_bytes())
        if candidate['planned_iterations'] != target:
            raise RuntimeError('native configuration has wrong training horizon')
        original['planned_iterations'] = target
        for key in ('snapshot_every', 'batch_size'):
            original[key] = candidate[key]
        for key in ('discount_interval', 'lcfr_until', 'prune_after', 'avg_after'):
            original['schedule'][key] = candidate['schedule'][key]
        candidate['buckets'] = original['buckets']
        if original != candidate:
            raise RuntimeError('native configuration changed non-schedule settings')
        destination.write_text(json.dumps(original, indent=2) + '\n')
        generated.unlink()
    return digest(destination)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', metavar='NEW_RUN')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    base = here.parent
    profile = json.loads((here / 'v7-threads.json').read_text())
    info = json.loads((base / 'logs' / (profile['template'] + '.launch.json')).read_text())
    config = base / 'runs' / profile['template'] / 'config.json'
    binary = base / 'releases' / profile['release'] / 'zoom8_mccfr'
    if digest(binary) != profile['binary_sha256'] or digest(config) != profile['config_sha256']:
        raise RuntimeError('release or configuration digest mismatch')
    count = profile['workers']
    target = profile.get('target', info['target'])
    if type(target) is not int or not 2 <= target <= (2**64 - 1) // 16:
        raise ValueError('invalid training target')
    single_socket = profile.get('single_socket', False)
    cpus = cpu_ids(count, single_socket)
    adaptive = profile.get('auto_socket', False)
    if adaptive and not profile['pin']:
        raise ValueError("automatic socket comparison needs pinned workers")
    if not set(cpus).issubset(os.sched_getaffinity(0)):
        raise RuntimeError('parent process has a restricted CPU mask')
    for i in range(112):
        sibling_path = Path('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list' % i)
        if sibling_path.read_text().strip() != '%d,%d' % (i, i + 112):
            raise RuntimeError('CPU topology changed')
        if single_socket or adaptive:
            package = sibling_path.with_name('physical_package_id')
            if int(package.read_text()) != i // 56:
                raise RuntimeError('CPU socket numbering changed')
    if not shutil.which('zstd'):
        raise RuntimeError('zstd unavailable')
    run = fresh_path(base, args.start or 'thread-profile-preview')
    env = settings(info['environment'], run, count, profile['preparation_threads'],
                   parallel=profile.get('parallel_claims', False), ledger=profile.get('parallel_ledger', False),
                   adaptive=adaptive, combine=profile.get('combine_claims', False))
    env['ZOOM8_PIN_WORKERS'] = '1' if profile['pin'] else '0'
    if (env.get('ZOOM8_NUMA_INTERLEAVE') != '1' or env.get('ZOOM8_CHECKPOINT_ZSTD') != '1'
            or env.get('ZOOM8_INDEX_GUARD_PCT') != '65' or info['ram_guard_gib'] != 64
            or info['disk_floor_gib'] != 50 or info['checkpoint_seconds'] != 21600):
        raise RuntimeError('guard or environment mismatch')
    cmd = ['/usr/bin/taskset', '-c', ','.join(map(str, cpus)), str(binary),
           'train-v7-timed', str(run), str(target)]
    data = {'workers': count, 'allowed': len(cpus), 'pin': profile['pin'], 'release': profile['release'], 'target': target,
            'combine_claims': env['ZOOM8_COMBINE_CLAIMS']=='1',
            'auto_socket': adaptive, 'single_socket': single_socket, 'preparation_threads': profile['preparation_threads'],
            'parallel_ledger': env['ZOOM8_PARALLEL_LEDGER'] == '1',
            'parallel_claims': env['ZOOM8_FAST_CLAIMS'] == '1', 'started': False}
    if not args.start:
        print(json.dumps(data))
        return
    os.umask(0o077)
    with (here / '.v7-launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for process in Path('/proc').glob('[0-9]*/comm'):
            try:
                if process.read_text().strip() == 'zoom8_mccfr':
                    raise RuntimeError('another V7 process is running')
            except FileNotFoundError:
                continue
        available = int(next(s for s in Path('/proc/meminfo').read_text().splitlines()
                             if s.startswith('MemAvailable:')).split()[1]) * 1024
        if available <= 64 * 2**30 or shutil.disk_usage(str(base)).free <= 50 * 2**30:
            raise RuntimeError('insufficient headroom')
        run.mkdir()
        config_sha = emit_config(config, run / 'config.json', profile['config_sha256'],
                                 target, binary, env['ZOOM8_BUCKETS'])
        child_env = {k: v for k, v in os.environ.items() if not k.startswith(('ZOOM8_', 'RAYON_'))}
        child_env.update(env)
        logs = base / 'logs'
        with (logs / (args.start + '.launch.json')).open('x') as receipt, \
                (logs / (args.start + '.jsonl')).open('xb') as out, \
                (logs / (args.start + '.stderr')).open('xb') as err:
            p = subprocess.Popen(cmd, cwd=str(base), stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=err, env=child_env, start_new_session=True)
            rec = dict(info, name=args.start, pid=p.pid, started=time.time(), command=cmd,
                       config_sha256=config_sha, target=target, prior_checkpoints=0,
                       environment=env, binary_sha256=profile['binary_sha256'], version=profile['release'])
            json.dump(rec, receipt, indent=2)
            receipt.flush()
            os.fsync(receipt.fileno())
            data.update(started=True, pid=p.pid)
            print(json.dumps(data))


if __name__ == '__main__':
    main()
