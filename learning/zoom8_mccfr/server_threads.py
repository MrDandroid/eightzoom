"""Server-local supervised V7 launch. Without --start or --resume, inspect only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def cpu_ids(n, single_socket=False):
    if not isinstance(single_socket, bool) or (single_socket and n != 112):
        raise ValueError("single socket placement requires 112 workers")
    if single_socket:
        return list(range(56)) + list(range(112, 168))
    if n not in (112, 168, 224):
        raise ValueError("unsupported worker count")
    return [i for i in range(224) if i < 112 or n == 224 or (n == 168 and i % 14 < 7)]


def settings(original, run, workers, pre, parallel=False, ledger=False, adaptive=False, combine=False,
             online_growth=False, sealed_generations=False, stage_prep_workers=0, stage_prep_mode="overlap"):
    cpu_ids(workers)
    if not isinstance(adaptive, bool) or (adaptive and workers != 224):
        raise ValueError("automatic socket comparison requires the full host")
    if not isinstance(combine, bool) or (combine and not parallel):
        raise ValueError("combined reservations require parallel claims")
    if not isinstance(ledger, bool):
        raise ValueError("ledger option must be boolean")
    if not isinstance(online_growth, bool):
        raise ValueError("online growth option must be boolean")
    if not isinstance(sealed_generations, bool) or (sealed_generations and not online_growth):
        raise ValueError("sealed generations require online growth")
    if type(stage_prep_workers) is not int or stage_prep_workers not in (0, 1, 4, 8):
        raise ValueError("stage preparation workers must be 0, 1, 4 or 8")
    if stage_prep_workers and not sealed_generations:
        raise ValueError("stage preparation requires sealed generations")
    if stage_prep_mode not in ("sync", "overlap"):
        raise ValueError("stage preparation mode must be sync or overlap")
    if not 0 <= pre <= 32:
        raise ValueError("invalid preparation pool")
    env = dict(original, ZOOM8_THREADS=str(workers), RAYON_NUM_THREADS=str(workers),
                ZOOM8_STAGE_PREP_WORKERS=str(stage_prep_workers), ZOOM8_STAGE_PREP_MODE=stage_prep_mode,
                ZOOM8_SEALED_GENERATIONS='1' if sealed_generations else '0',
                ZOOM8_ONLINE_GROWTH='1' if online_growth else '0',
                ZOOM8_COMBINE_CLAIMS='1' if combine else '0',
                ZOOM8_AUTO_SOCKET='1' if adaptive else '0',
                ZOOM8_PARALLEL_LEDGER='1' if ledger else '0',
                ZOOM8_FAST_CLAIMS='1' if parallel else '0',
                ZOOM8_PRETOUCH_THREADS=str(pre), ZOOM8_STOP_FILE=str(run / 'stop.request'))
    if online_growth:
        from auto_capacity import GEOMETRY
        for key in GEOMETRY:
            env.pop(key, None)
    return env


def check_capabilities(features, online_growth, sealed_generations=False, stage_prep_workers=0):
    if features.get('v7_supervised_growth') is not True:
        raise RuntimeError('release lacks supervised capacity growth support')
    if stage_prep_workers and features.get('v7_stage_prepare') is not True:
        raise RuntimeError('release lacks guarded stage preparation')
    if sealed_generations and features.get('v7_sealed_generations') is not True:
        raise RuntimeError('release lacks sealed generation support')
    if online_growth and features.get('v7_online_growth') is not True:
        raise RuntimeError('release lacks online capacity growth support')


def fresh_path(base, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError("choose a new run name")
    run = base / 'runs' / name
    if run.exists() or run.is_symlink() or run.resolve() != run:
        raise ValueError("refusing to reuse an existing or redirected run")
    return run


def resume_path(base, name, receipt_path, target):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('invalid run name')
    run = base / 'runs' / name
    if (not run.is_dir() or run.resolve() != run or receipt_path.resolve() != receipt_path
            or not receipt_path.is_file() or (run / 'config.json').is_symlink()):
        raise ValueError('existing run and original receipt required')
    receipt = json.loads(receipt_path.read_bytes())
    config = json.loads((run / 'config.json').read_bytes())
    if (receipt.get('name') != name or receipt.get('target') != target
            or config.get('planned_iterations') != target
            or receipt.get('config_sha256') != digest(run / 'config.json')):
        raise ValueError('existing run configuration, target or identity mismatch')
    if not any(run.glob('checkpoint-*/complete.json')):
        raise ValueError('existing run has no committed checkpoint')
    return run, receipt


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
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--start', metavar='NEW_RUN')
    action.add_argument('--resume', metavar='EXISTING_RUN')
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
    online_growth = profile.get('online_growth', False)
    sealed_generations = profile.get('sealed_generations', False)
    prep_workers = profile.get('stage_prep_workers', 0)
    prep_mode = profile.get('stage_prep_mode', 'overlap')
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
    logs = base / 'logs'
    name = args.resume or args.start or 'thread-profile-preview'
    receipt_path = logs / (name + '.launch.json')
    prior = None
    if args.resume:
        run, prior = resume_path(base, name, receipt_path, target)
    else:
        run = fresh_path(base, name)
    env = settings((prior or info)['environment'], run, count, profile['preparation_threads'],
                   parallel=profile.get('parallel_claims', False), ledger=profile.get('parallel_ledger', False),
                   adaptive=adaptive, combine=profile.get('combine_claims', False), online_growth=online_growth,
                   sealed_generations=sealed_generations, stage_prep_workers=prep_workers, stage_prep_mode=prep_mode)
    env['ZOOM8_PIN_WORKERS'] = '1' if profile['pin'] else '0'
    host_sized = profile.get('host_sized_index', False)
    if not isinstance(host_sized, bool) or (host_sized and not online_growth):
        raise ValueError('host-sized fresh index requires online growth')
    env['ZOOM8_HOST_SIZED_INDEX'] = '1' if host_sized else '0'
    if (env.get('ZOOM8_NUMA_INTERLEAVE') != '1' or env.get('ZOOM8_CHECKPOINT_ZSTD') != '1'
            or env.get('ZOOM8_INDEX_GUARD_PCT') != '65' or info['ram_guard_gib'] != 64
            or info['disk_floor_gib'] != 50 or info['checkpoint_seconds'] != 21600):
        raise RuntimeError('guard or environment mismatch')
    cmd = ['/usr/bin/taskset', '-c', ','.join(map(str, cpus)), str(binary),
           'train-v7-timed', str(run), str(target)]
    data = {'workers': count, 'allowed': len(cpus), 'pin': profile['pin'], 'release': profile['release'], 'target': target,
            'online_growth': online_growth, 'sealed_generations': sealed_generations,
            'stage_prep_workers': prep_workers, 'stage_prep_mode': prep_mode,
            'combine_claims': env['ZOOM8_COMBINE_CLAIMS']=='1',
            'auto_socket': adaptive, 'host_sized_index': host_sized, 'single_socket': single_socket, 'preparation_threads': profile['preparation_threads'],
            'parallel_ledger': env['ZOOM8_PARALLEL_LEDGER'] == '1',
            'parallel_claims': env['ZOOM8_FAST_CLAIMS'] == '1', 'started': False}
    if not (args.resume or args.start):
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
        from auto_capacity import GIB, floor_reason, publish, resources
        pressure = floor_reason(resources(run if prior else run.parent), (64 * GIB, 50 * GIB))
        if pressure:
            raise RuntimeError(pressure)
        # Probe the selected binary before writing any launch state. Older builds
        # must not be accidentally published as the new production release.
        features = json.loads(subprocess.check_output([str(binary), 'capabilities']))
        if host_sized and features.get('v7_host_sized_index') is not True:
            raise RuntimeError('release lacks host-sized index preparation')
        check_capabilities(features, online_growth, sealed_generations, prep_workers)
        if prior:
            config_sha = prior['config_sha256']
        else:
            run.mkdir()
            config_sha = emit_config(config, run / 'config.json', profile['config_sha256'],
                                     target, binary, env['ZOOM8_BUCKETS'])
        child_env = {k: v for k, v in os.environ.items() if not k.startswith(('ZOOM8_', 'RAYON_'))}
        child_env.update(env)
        if not prior and receipt_path.exists():
            raise FileExistsError(str(receipt_path))
        mode = 'ab' if prior else 'xb'
        with (logs / (name + '.jsonl')).open(mode) as out, (logs / (name + '.stderr')).open(mode) as err:
            supervisor = [sys.executable, str(here / 'auto_capacity.py'), '--run', str(run),
                          '--target', str(target), '--receipt', str(receipt_path),
                          '--ram-floor-gib', '64', '--disk-floor-gib', '50',
                          '--launch-lock-fd', str(lock.fileno()), '--'] + cmd
            rec = dict(prior or info, name=name, pid=None, supervisor_pid=None, phase='starting',
                       started=(prior['started'] if prior else time.time()), command=cmd,
                       config_sha256=config_sha, target=target, environment=env,
                       binary_sha256=profile['binary_sha256'], version=profile['release'])
            if not prior:
                rec['prior_checkpoints'] = 0
            publish(receipt_path, rec)
            try:
                p = subprocess.Popen(supervisor, cwd=str(base), stdin=subprocess.DEVNULL, stdout=out,
                                     stderr=err, env=child_env, start_new_session=True,
                                     pass_fds=(lock.fileno(),))
            except OSError:
                rec['phase'] = 'launch_failed'
                publish(receipt_path, rec)
                raise
            data.update(started=True, supervisor_pid=p.pid, receipt=str(receipt_path))
            print(json.dumps(data))


if __name__ == '__main__':
    main()
