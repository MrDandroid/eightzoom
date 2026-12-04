"""Actual configured-worker native continuation, with status and resource guards."""
import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil
from .jobs import ProcessTree
from .resource_estimator import REPO, BUCKETS, GIB, MIB
from .readiness_calibration import sha
from .capacity import CapacityBudgetError, plan_from_manifest

OUTPUTS = REPO.parent.parent / 'outputs'
CONTROL = OUTPUTS / 'zoom8-live-training-control'
CURRENT = CONTROL / 'current.json'
SOURCE = OUTPUTS / 'zoom8-growth1m-v1-r3'
EXE = REPO.parent.parent / 'build/zoom8-coverage-storage-build/release/train_growth.exe'
ROLLING_EXE = REPO.parent.parent / 'build/zoom8-rolling-v1/release/train_growth.exe'
RESIDENT_EXE = REPO.parent.parent / 'build/zoom8-incremental-history-v1/release/train_growth.exe'
INCREMENTAL_RELEASE = REPO / 'experiments/zoom8-incremental-history-v1/release.json'
FOLD_CHECKPOINT_EXE = REPO.parent.parent / 'build/zoom8-fold-checkpoint-v1/release/train_growth.exe'
FOLD_CHECKPOINT_RELEASE = REPO / 'experiments/zoom8-fold-checkpoint-v1/release.json'
SHA_AVERAGE_EXE = REPO / 'experiments/zoom8-sha-averages-v1/windows-x64/train_growth.exe'
SHA_AVERAGE_RELEASE = REPO / 'experiments/zoom8-sha-averages-v1/release.json'
SHA_LONG_HORIZON = 183_000_000_000
DEFAULT_CHECKPOINT_MINUTES = 30
# Iteration-based jobs already on disk keep their original scheduling contract.
SAVE_INTERVAL = 50_000
ROLLING = 'derive-from-raw-and-sums-v1'
ACTIVE = {'starting', 'loading', 'training', 'saving', 'stopping'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.next')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def resource_stop(rss, available, free, rss_limit=14*GIB, *, protection_only=False):
    if not protection_only and rss > rss_limit:
        return 'owned_rss_above14GiB' if rss_limit == 14*GIB else 'owned_rss_above_memory_limit'
    if available < 4*GIB:
        return 'available_ram_below4GiB'
    floor=50*GIB if protection_only else 80*GIB
    if free < floor:
        return 'disk_below50GiB' if protection_only else 'disk_below80GiB'
    return None


def continuous_budget(available=None):
    """Allocation admission for this restore, never a fixed process RSS guard."""
    available=psutil.virtual_memory().available if available is None else available
    if available<=4*GIB:
        raise ValueError('系统可用内存已触及4GiB保护线')
    return available-4*GIB


def session_target(before,target):
    # A durable recovery boundary, not an overall experiment endpoint.
    return before+SAVE_INTERVAL if target is None else target


def validate_checkpoint_minutes(value):
    if type(value) is not int or not 0 < value <= (2**64-1)//60:
        raise ValueError('自动存档间隔必须是可表示为秒数的正整数分钟。')
    return value


def average_horizon(source, target):
    """Freeze averaging cadence independently of save/restart and stopping limits."""
    if 'postflop_schedule' in source:
        saved = source['postflop_schedule']
        if not isinstance(saved, dict) or saved.get('format') != 'sharingan-scaled-v1':
            raise ValueError('无法识别检查点中的翻后累计日程。')
        horizon = saved.get('horizon')
    else:
        horizon = SHA_LONG_HORIZON if target is None else target
    if type(horizon) is not int or not 0 < horizon < 2**64:
        raise ValueError('翻后累计的计划轮数无效。')
    return horizon


def checkpoint_disk_reserve(manifest, *, disk_average_plan=None):
    """Budget the next rolling save before reclaiming either recovery copy."""
    raw=manifest['raw_proofs'][str(manifest['completed_boundary'])]['path']
    sums = Path(manifest['post_sums']['path'])
    payload = Path(raw).stat().st_size + sums.stat().st_size
    if disk_average_plan is not None:
        # Capacity, not the old file length, bounds the next fold. Any number
        # of folds can precede the next time-based save, including promotion.
        # The previous working file and replacement coexist until publication.
        arena = disk_average_plan['allocation_slots']
        rows = min(arena, disk_average_plan['index_capacity'])
        raw_limit = 24 + 18*rows + 4*arena
        payload = max(payload, raw_limit + 2*(8*arena+24))
    return payload*5//4+GIB


def receive_checkpoint(event, status, root, training, game, seed, parent_hash, ack):
    """Publish only durable generations and admit each following in-process cycle."""
    number = event['boundary']
    previous = status['last_saved_iteration']
    if (type(number) is not int or number <= previous or number != status['iteration']
            or type(event.get('awaiting_ack')) is not bool):
        raise ValueError('Resident checkpoint is not the latest completed batch')
    version = training/f'manifest-{number}.json'
    saved = read(version)
    validate_source(saved, seed, game)
    if (not version.samefile(event['manifest']) or saved != read(training/'manifest.json')
            or saved['completed_boundary'] != number or saved['last_session']['resume_from'] != previous
            or saved['parent_raw_sha256'] != parent_hash or saved['post_model'].get('storage') != ROLLING):
        raise ValueError('Resident generation is unpublished or has a different parent')
    if status.get('postflop_horizon') is not None and saved.get('postflop_schedule', {}).get('horizon') != status['postflop_horizon']:
        raise ValueError('检查点的翻后累计日程与本次训练设置不一致。')
    checkpoint = training/f'checkpoint-{number}'
    raw = saved['raw_proofs'][str(number)]
    for name, record in [('raw.bin', raw), ('snapshots.sum', saved['post_sums'])]:
        payload = checkpoint/name
        if not payload.is_file() or not payload.samefile(record['path']):
            raise ValueError('Resident checkpoint payload differs from published generation')
    status.update(last_saved_iteration=number, last_saved_manifest=str(version),
                  checkpoint_saved=True)
    if status.get('checkpoint_minutes') is None:
        status['next_autosave_boundary'] = number+SAVE_INTERVAL
    else:
        status.pop('next_autosave_time', None)
    atomic(root/'status.json', status)
    status['retired_checkpoints'] = retire_rolling(training, number)
    if event['awaiting_ack'] and not (root/'STOP').exists():
        reserve = checkpoint_disk_reserve(saved, disk_average_plan=(status['capacity_plan']
                                          if status.get('postflop_horizon') is not None else None))
        status['next_checkpoint_reserve_bytes'] = reserve
        if psutil.virtual_memory().available < 4*GIB:
            status['stop_requested_reason'] = 'available_ram_below4GiB'
            request_stop(root)
        elif shutil.disk_usage(root).free - reserve < 50*GIB:
            status['stop_requested_reason'] = 'disk_checkpoint_reserve50GiB'
            request_stop(root)
        else:
            atomic(ack, number)
    return raw['sha256']


def owned_store(directory):
    return (directory.resolve() == directory and directory.name == 'model'
            and directory.parent.parent == OUTPUTS.resolve()
            and directory.parent.name.startswith('zoom8-live-training-'))


def can_reuse_rolling_store(source_file, source):
    if source.get('post_model', {}).get('storage') != ROLLING:
        return False
    directory = source_file.resolve().parent
    if not owned_store(directory) or read(directory/'manifest.json') != source:
        return False
    # If a save was interrupted, resume the published generation in a fresh store.
    return not (directory/'manifest.next.json').exists() and not any(
        path.name.removeprefix('checkpoint-').isdigit()
        and int(path.name.removeprefix('checkpoint-')) > source['completed_boundary']
        for path in directory.glob('checkpoint-*'))


def pin_saved_checkpoint(manifest_path):
    """Pin exactly the published generation selected in the progress panel."""
    import msvcrt
    manifest = read(manifest_path)
    number = manifest['completed_boundary']
    directory = Path(manifest_path).resolve().parent
    if manifest.get('post_model', {}).get('storage') != ROLLING:
        return number  # legacy checkpoints never participate in rotation
    checkpoint = directory/f'checkpoint-{number}'
    if not owned_store(directory) or checkpoint.resolve() != checkpoint:
        raise ValueError('无法确认检查点目录')
    with (checkpoint/'retention.lock').open('r+b') as lease:
        msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
        if not all((checkpoint/name).is_file() for name in ('raw.bin','snapshots.sum')):
            raise ValueError('该检查点已轮换')
        (checkpoint/'KEEP').touch()
    return number


def retire_rolling(directory, boundary):
    """Retire only local, committed rolling payloads. History chunks are shared."""
    import msvcrt
    if not owned_store(directory):
        raise ValueError('Not an owned live model directory')
    generations = []
    for checkpoint in directory.glob('checkpoint-*'):
        number = checkpoint.name.removeprefix('checkpoint-')
        if not number.isdigit() or int(number) > boundary or checkpoint.resolve() != checkpoint:
            continue
        if (checkpoint/'retention.lock').is_file():
            generations.append((int(number), checkpoint))
    retired = []
    for number, checkpoint in sorted(generations)[:-2]:
        payloads = [checkpoint/'raw.bin', checkpoint/'snapshots.sum']
        if (checkpoint/'KEEP').exists() or not any(p.exists() for p in payloads):
            continue
        meta = read(directory/f'manifest-{number}.json')
        records = [meta['raw_proofs'][str(number)], meta['post_sums']]
        if (meta['completed_boundary'] != number or meta['post_model'].get('storage') != ROLLING
                or any(p.resolve() != p or Path(os.path.realpath(r['path']).removeprefix('\\\\?\\')) != p
                       for p, r in zip(payloads, records))):
            raise ValueError('Refusing to retire an unverified checkpoint path')
        with (checkpoint/'retention.lock').open('r+b') as lease:
            try:
                msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                continue  # active evaluation; try again after the next save
            if not (checkpoint/'KEEP').exists():
                for p in payloads:
                    p.unlink(missing_ok=True)
                retired.append(number)
    return retired


def resolve_memory_limit(value, total=None, available=None):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('内存上限请填非负数字；0 表示自动。')
    if total is None or available is None:
        host = psutil.virtual_memory()
        total, available = host.total, host.available
    if value > (total-4*GIB)/GIB:
        raise ValueError('内存上限超过本机可安全使用的内存，请降低上限。')
    limit = available-4*GIB if value == 0 else int(value*GIB)
    if limit < 4*GIB or limit > total-4*GIB:
        raise ValueError('内存上限至少4GiB，并须为系统保留至少4GiB；请降低上限或先释放内存。')
    return int(limit)


def resolve_workers(threads, available=None):
    if available is None:
        from .cpu_workers import available_workers
        available=available_workers()
    if type(threads) is not int or threads < -1:
        raise ValueError('线程数必须为整数，0/-1 表示全部可用线程')
    workers = available if threads in (0, -1) else threads
    if not 1 <= workers <= available:
        raise ValueError(f'线程数必须在 1 到 {available} 之间')
    return workers


def validate_source(source, seed, expected_game):
    allocation = source.get('runtime_allocation_slots')
    index = source.get('runtime_index_max_infosets', allocation//2 if type(allocation) is int else None)
    if (source.get('format') != 'zoom8-lazy-growth-v1' or source.get('seed') != seed
            or source.get('completed_boundary', 0) < 1000000
            or source.get('game') != expected_game
            or type(allocation) is not int or allocation < 1 << 26
            or type(index) is not int or index <= 0):
        raise ValueError('Source checkpoint/rules/allocation do not match current approved model')


def apply_event(state, event):
    if event.get('event') == 'live-runtime':
        if event.get('workers') != state['requested_workers']:
            raise ValueError('Actual native worker count does not match requested configuration')
        state.update(workers=event['workers'], workers_verified=True)
    elif event.get('event') == 'live-geometry':
        plan = state['capacity_plan']
        for key in ('allocation_slots', 'index_max_infosets', 'index_capacity'):
            if event.get(key) != plan[key]:
                raise ValueError('Actual native geometry differs from admitted capacity plan')
        state.update(geometry_verified=True, allocation_slots=event['allocation_slots'],
                     index_capacity=event['index_capacity'], used_slots=event['used_slots'],
                     infosets=event['infosets'])
    elif event.get('event') == 'live-history':
        state.update(history_storage=event['format'],history_frames=event['frames'],
                     history_cache_limit_bytes=event['cache_limit_bytes'],
                     history_window_frames=event['window_frames'])
    elif event.get('event') == 'postflop-averaging':
        state.update(postflop_sum_bits=event['bits'], postflop_count=event['count'],
                     next_postflop_boundary=event.get('next_boundary'))
    elif event.get('event') == 'checkpoint-clock-started':
        minutes = state.get('checkpoint_minutes')
        if minutes is None or event.get('interval_seconds') != minutes*60:
            raise ValueError('定时存档间隔与本次训练设置不一致。')
        state['next_autosave_time'] = time.time()+minutes*60
    elif event.get('event') == 'live-stage':
        stage = event['stage']
        if stage != 'training':
            state.pop('next_autosave_time', None)
        state['stage'] = stage
        state['state'] = ('training' if stage == 'training' else 'saving' if stage in
                          ('saving_checkpoint', 'exporting_average') else 'loading')
    elif event.get('event') == 'growth-boundary':
        old = state['iteration']
        new = event['boundary']
        if type(new) is not int or new <= old or new % 1000:
            raise ValueError('Native progress is not a new completed batch')
        state.update(state='training', stage='training', iteration=new,
                     additional_iterations=new-state['initial_iteration'],
                     iterations_per_second=(new-old)/event['seconds'] if event.get('seconds', 0) > 0 else None,
                     infosets=event.get('infosets'), used_slots=event.get('used_slots'),
                     nodes_this_session=event.get('native_nodes_local'))


def continue_session(reason, before, after, *, continuous=False):
    return after > before and (reason in (
        'periodic_checkpoint', 'checkpoint_window', 'capacity_save_watermark', 'index_save_watermark')
        or (continuous and reason is None))


def training_request(request):
    seed=request.get('seed',11)
    if type(seed) is not int or seed not in (11,22,33):
        raise ValueError('Unapproved training seed')
    if request.get('continuous'):
        if request.get('deadline') is not None or request.get('target_iteration') is not None:
            raise ValueError('持续训练不能设置总截止或最终迭代上限')
        return seed,None
    target=request.get('target_iteration',100000000)
    if type(target) is not int or not 1000000<=target<=100000000 or target%1000:
        raise ValueError('Training target must be a supported batch boundary')
    return seed,target


def deadline_reason(deadline, now):
    if deadline is not None:
        if now>=deadline:return 'campaign_deadline'
        if now>=deadline-300:return 'campaign_deadline_save'
    return None


def active_run():
    try:
        current = read(CURRENT)
        proc = psutil.Process(current['pid'])
        if (proc.is_running() and abs(proc.create_time()-current['created']) < .01
                and any(m in proc.cmdline() for m in (
                    'verification.zoom8_selfplay.live_training',
                    'verification.zoom8_selfplay.learning_campaign'))):
            return Path(current['root'])
    except (OSError, ValueError, KeyError, psutil.Error):
        pass
    return None


def source_manifest():
    """Resume the last verified durable live checkpoint, or the frozen1M base."""
    try:
        current = read(CURRENT)
        previous = read(Path(current['root'])/'status.json')
        campaign=previous.get('campaign',False)
        candidate = Path(previous['resume_seed11_manifest'] if campaign else previous['last_saved_manifest']).resolve()
        saved=previous['resume_seed11_iteration'] if campaign else previous['last_saved_iteration']
        if (candidate.is_relative_to(OUTPUTS.resolve())
                and saved > 1000000 and candidate.is_file()):
            return candidate
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return SOURCE/'seed-11/manifest.json'


def start_background(threads=None, memory_gib=None, *, require_new=False, continuous=False,
                     resident_checkpoints=None, checkpoint_minutes=None, checkpoint_on_postflop_average=None,
                     target_iteration=None):
    CONTROL.mkdir(exist_ok=True)
    if checkpoint_on_postflop_average is not None and type(checkpoint_on_postflop_average) is not bool:
        raise ValueError('翻后平均策略更新时存档的设置必须为开或关。')
    target_args = dict(target_iteration=target_iteration) if target_iteration is not None else {}
    _, target = training_request(dict(continuous=continuous, **target_args))
    existing = active_run()
    if existing:
        if require_new:
            raise RuntimeError('已有训练任务，验证程序不能接管或停止该任务。')
        current = read(existing/'status.json') if continuous or threads is not None or memory_gib is not None or target_args else {}
        if target_args and read(existing/'source.json').get('target_iteration', 100_000_000) != target:
            raise RuntimeError('当前任务的总迭代上限与本次设置不同。')
        if threads is not None:
            if current.get('requested_workers', current.get('workers')) != resolve_workers(threads):
                raise RuntimeError('当前任务线程数不同，请先保存后停止，再按新设置启动。')
        if continuous and not current.get('continuous'):
            raise RuntimeError('当前是旧的有限任务，请先保存后停止，再开始持续训练。')
        if checkpoint_on_postflop_average is not None:
            if read(existing/'source.json').get('checkpoint_on_postflop_average', False) != checkpoint_on_postflop_average:
                raise RuntimeError('当前训练使用不同的存档方式。保存后停止，再按新设置启动。')
        if resident_checkpoints is not None:
            actual = read(existing/'source.json').get('resident_checkpoints', False)
            if actual != resident_checkpoints:
                raise RuntimeError('当前任务使用不同的检查点模式。')
        if not continuous and memory_gib is not None and memory_gib != current.get('requested_memory_gib', 14):
            raise RuntimeError('当前任务的内存设置不同，请先保存后停止，再按新设置启动。')
        return existing
    try:
        settings = read(CONTROL/'settings.json')
    except (OSError, ValueError):
        settings = {}
    if threads is None:
        threads = settings.get('threads', 0)
    if memory_gib is None:
        memory_gib = settings.get('memory_gib', 0)
    if resident_checkpoints is None:
        resident_checkpoints = continuous
    if checkpoint_on_postflop_average is None:
        checkpoint_on_postflop_average = resident_checkpoints and settings.get('checkpoint_on_postflop_average') is True
    if checkpoint_on_postflop_average and not resident_checkpoints:
        raise ValueError('翻后平均策略更新时存档仅适用于持续驻留训练。')
    if resident_checkpoints:
        if not continuous:
            raise ValueError('同进程检查点仅适用于持续训练')
        if checkpoint_minutes is None:
            checkpoint_minutes = settings.get('checkpoint_minutes', DEFAULT_CHECKPOINT_MINUTES)
        validate_checkpoint_minutes(checkpoint_minutes)
    elif checkpoint_minutes is not None:
        raise ValueError('按时间存档仅适用于持续驻留训练。')
    workers = resolve_workers(threads)
    rss_limit = continuous_budget() if continuous else resolve_memory_limit(memory_gib)
    from .resource_estimator import host_info
    selected = source_manifest()
    initial_source = read(selected)
    validate_source(initial_source,11,read(REPO/'configs/zoom8-selfplay-current.json'))
    if target is not None and target < initial_source['completed_boundary']:
        raise ValueError('本次总迭代上限低于已有存档进度。')
    horizon = average_horizon(initial_source, target)
    capacity = plan_from_manifest(initial_source, workers, rss_limit, host_info().bucket_bytes,
                                  protection_only=continuous, disk_averages=True)
    use_incremental = (continuous or initial_source.get('post_model', {}).get('storage') == ROLLING
                       or initial_source.get('storage_archive', {}).get('contains_incremental_frames') is True)
    executable = SHA_AVERAGE_EXE
    if not executable.is_file():
        if resident_checkpoints:
            raise RuntimeError('未找到所选存档方式的定时训练程序：'+str(executable))
        raise RuntimeError('Native Release trainer is not built')
    expected = read(SHA_AVERAGE_RELEASE)['train_growth.exe']
    if sha(executable) != expected:
        raise ValueError('翻后累计训练程序与已验证的 Release 指纹不一致。')
    root = OUTPUTS / f'zoom8-live-training-{time.time_ns()}'
    root.mkdir()
    initial = initial_source['completed_boundary']
    cadence = {} if checkpoint_minutes is None else dict(checkpoint_minutes=checkpoint_minutes,
                                                       checkpoint_on_postflop_average=checkpoint_on_postflop_average)
    atomic(root/'source.json', dict(manifest=str(selected), workers=workers, executable=str(executable), requested_threads=threads,
                                   requested_memory_gib=memory_gib, rss_limit_bytes=rss_limit,
                                   continuous=continuous,protection_only=continuous,resident_checkpoints=resident_checkpoints,
                                   capacity_plan=capacity, rolling_history_writer=use_incremental, **cadence,
                                   executable_sha256=expected, postflop_horizon=horizon, **target_args))
    settings.update(threads=threads, memory_gib=memory_gib, **cadence)
    atomic(CONTROL/'settings.json', settings)
    atomic(root/'status.json', dict(state='starting', stage='starting', iteration=initial,
                                   initial_iteration=initial, last_saved_iteration=initial,
                                   last_saved_manifest=str(selected),
                                   additional_iterations=0, workers=None, requested_workers=workers,
                                   requested_memory_gib=memory_gib, rss_limit_bytes=rss_limit,
                                   continuous=continuous,protection_only=continuous,
                                   workers_verified=False, seed=11, started=time.time(), postflop_horizon=horizon, **cadence))
    with (root/'controller.log').open('xb') as log:
        proc = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', '-m',
                                 'verification.zoom8_selfplay.live_training', str(root)],
                                cwd=REPO, stdout=log, stderr=log,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    # Only the controller holding controller_lock may publish CURRENT.
    return root


def request_stop(root):
    root = Path(root).resolve()
    if root.parent != OUTPUTS.resolve() or not root.name.startswith('zoom8-live-training-'):
        raise ValueError('Not an owned live training directory')
    (root/'STOP').touch(exist_ok=True)


@contextlib.contextmanager
def controller_lock():
    import msvcrt
    CONTROL.mkdir(exist_ok=True)
    with (CONTROL/'controller.lock').open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0')
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def run(root):
    root = Path(root).resolve()
    if root.parent != OUTPUTS.resolve() or not root.name.startswith('zoom8-live-training-'):
        raise ValueError('Owned canonical output directory required')
    status = read(root/'status.json')
    status_path = root/'status.json'
    proc = tree = None
    try:
        with controller_lock():
            atomic(CURRENT, dict(root=str(root), pid=os.getpid(), created=psutil.Process().create_time()))
            request = read(root/'source.json')
            seed,target=training_request(request)
            continuous=bool(request.get('continuous'))
            resident = bool(request.get('resident_checkpoints'))
            minutes = request.get('checkpoint_minutes')
            save_on_average = request.get('checkpoint_on_postflop_average', False)
            if type(save_on_average) is not bool or (save_on_average and minutes is None):
                raise ValueError('翻后平均策略更新时存档需要有效的定时存档设置。')
            if minutes is not None:
                validate_checkpoint_minutes(minutes)
                if not resident:
                    raise ValueError('Timed checkpoints require a resident trainer')
            if resident and not continuous:
                raise ValueError('Resident checkpoints require continuous training')
            protection_only=continuous
            deadline=request.get('deadline')
            source_file = Path(request['manifest'])
            workers = resolve_workers(request['workers'])
            rss_limit = request.get('rss_limit_bytes', 14*GIB)
            save_watermark = rss_limit-max(int(.35*GIB), int(rss_limit*.03))
            source = read(source_file)
            validate_source(source, seed, read(REPO/'configs/zoom8-selfplay-current.json'))
            horizon = request.get('postflop_horizon')
            if horizon is not None and (type(horizon) is not int or horizon != average_horizon(source, target)):
                raise ValueError('训练请求的翻后累计日程与检查点或计划不一致。')
            if horizon is None and 'postflop_schedule' in source:
                raise ValueError('旧版训练任务无法恢复新版翻后累计日程。')
            training = root/'model'
            if continuous and can_reuse_rolling_store(source_file, source):
                training = source_file.resolve().parent
            else:
                training.mkdir()
                shutil.copy2(source_file.parent/'config.json', training/'config.json')
                shutil.copy2(source_file, training/'manifest.json')
            executable = root/'train_growth.exe'
            selected_executable=Path(request.get('executable',EXE))
            shutil.copy2(selected_executable, executable)
            if request.get('executable_sha256') and sha(executable)!=request['executable_sha256']:
                raise ValueError('Frozen trainer executable changed')
            status.update(root=str(root), initial_iteration=source['completed_boundary'],
                          iteration=source['completed_boundary'], last_saved_iteration=source['completed_boundary'],
                          last_saved_manifest=str(source_file), source=str(source_file), state='loading',
                          stage='verifying_inputs', rss_peak_bytes=0, seed=seed,
                          continuous=continuous,protection_only=protection_only,checkpoint_minutes=minutes,
                          checkpoint_on_postflop_average=save_on_average, postflop_horizon=horizon,
                          target_iteration=target,target_mode=('continuous' if continuous else
                              'fixed' if target<100000000 else 'until_stop_or_resource_limit'),
                          rss_limit_bytes=rss_limit, save_watermark_bytes=save_watermark,
                          requested_memory_gib=request.get('requested_memory_gib', 14))
            atomic(root/'run-config.json', dict(source=str(source_file), workers=workers,
                   requested_threads=request['requested_threads'], seed=seed,target_iteration=target,deadline=deadline,
                   continuous=continuous,protection_only=protection_only,resident_checkpoints=resident,
                   checkpoint_minutes=minutes, checkpoint_on_postflop_average=save_on_average, postflop_horizon=horizon,
                   capacity_policy=('lossless-native-admission-host-floor-only-v1' if continuous else
                                    'lossless-independent-index-from-memory-budget-v1'),
                   initial_capacity_plan=request['capacity_plan'], rss_limit=None if protection_only else rss_limit, available_floor=4*GIB,
                   requested_memory_gib=request.get('requested_memory_gib', 14),
                   disk_floor=(50 if protection_only else 80)*GIB, disk_policy='latest_user_available_disk_instruction',
                   source_manifest_sha256=sha(source_file), native_executable_sha256=sha(executable),
                   sources_sha256={str(p.relative_to(REPO)):sha(p) for p in [
                       REPO/'learning/zoom8_average_v2/src/train_growth.rs',
                       REPO/'learning/zoom8_average_v2/src/capture_cache.rs',
                       REPO/'learning/zoom8_average_v2/src/delta_capture.rs',
                       REPO/'learning/zoom8_average_v2/src/incremental_archive.rs',
                       REPO/'learning/zoom8_average_v2/src/history_equivalence.rs',
                       REPO/'learning/zoom8_average_v2/src/temporal_average.rs',
                       REPO/'learning/zoom8_average_v2/src/policy.rs',
                       REPO/'learning/zoom8_average_v2/src/lazy_average.rs',
                       REPO/'verification/zoom8_selfplay/live_training.py',
                       REPO/'verification/zoom8_selfplay/capacity.py',
                       REPO/'learning/zoom8_average_v2/src/disk_history.rs',
                       REPO/'learning/zoom8_average_v2/src/history_pages.rs',
                       REPO/'learning/zoom8_average_v2/src/scale_memory.rs',
                       REPO/'learning/zoom8_mccfr/src/trainer.rs',
                       REPO/'learning/zoom8_mccfr/src/checkpoint_io.rs',
                       REPO/'learning/zoom8_mccfr/src/wide_snapshot.rs',
                       REPO/'learning/zoom8_mccfr/src/disk_snapshot.rs',
                       REPO/'learning/zoom8_average_v2/src/postflop_schedule.rs',
                       REPO/'learning/zoom8_mccfr/src/capture_updates.rs',
                       REPO/'learning/zoom8_mccfr/src/cpu_workers.rs',
                       REPO/'verification/zoom8_selfplay/cpu_workers.py',
                       REPO/'configs/zoom8-selfplay-current.json']},
                   preserves_frozen_models=True, promotion_evidence=False))
            while not (root/'STOP').exists():
                if deadline_reason(deadline,time.time()):
                    status.update(state='stopped',stage='saved',stop_reason='campaign_deadline_save')
                    break
                current_source = read(training/'manifest.json')
                from .resource_estimator import host_info
                if continuous:
                    if psutil.virtual_memory().available<=4*GIB:
                        status.update(state='stopped',stage='resource_stop',stop_reason='available_ram_below4GiB')
                        break
                    rss_limit=continuous_budget()
                try:
                    capacity = plan_from_manifest(current_source, workers, rss_limit, host_info().bucket_bytes,
                                                  protection_only=continuous, disk_averages=horizon is not None)
                except CapacityBudgetError as exc:
                    status.update(state='stopped', stage='saved', stop_reason='memory_restore_protection' if continuous else 'capacity_memory_budget',
                                  capacity_message=str(exc))
                    break
                if continuous:
                    disk_reserve = checkpoint_disk_reserve(current_source, disk_average_plan=capacity if horizon is not None else None)
                    status['next_checkpoint_reserve_bytes'] = disk_reserve
                    if shutil.disk_usage(root).free-disk_reserve < 50*GIB:
                        status.update(state='stopped', stage='saved', stop_reason='disk_checkpoint_reserve50GiB')
                        break
                before = current_source['completed_boundary']
                next_boundary=session_target(before,target) if minutes is None else None
                # Resident workers continue until STOP, timeout or capacity replan.
                # The native API requires an aligned u64 target even in continuous mode.
                native_target = (2**64-1)//1000*1000 if resident else next_boundary
                command = [str(executable), '--seed', str(seed), '--target', str(native_target), '--buckets', str(BUCKETS),
                           '--out-dir', str(training), '--resume', '--temporal', '--disk-history',
                           '--allocation-slots', str(capacity['allocation_slots']),
                           '--index-infosets', str(capacity['index_max_infosets']),
                           '--live-memory-bytes', str(rss_limit),
                           '--seconds', str(min(36000,int(deadline-time.time())) if deadline else 36000),
                           '--live-stop', str(root/'STOP'), '--threads', str(workers)]
                if horizon is not None:
                    command.extend(['--postflop-horizon', str(horizon)])
                if continuous or request.get('rolling_history_writer', False):
                    command.append('--rolling')
                index = status.get('sessions', 0)+1
                ack = root/f'resident-ack-{index}.json'
                if resident:
                    parent_hash = current_source['raw_proofs'][str(before)]['sha256']
                    if minutes is None:
                        command.extend(['--resident-checkpoint-every', str(SAVE_INTERVAL)])
                    else:
                        command.extend(['--resident-checkpoint-seconds', str(minutes*60)])
                        if save_on_average:
                            command.append('--checkpoint-on-postflop-average')
                    command.extend(['--resident-ack', str(ack)])
                status.update(sessions=index, state='loading', stage='verifying_inputs',
                              capacity_plan=capacity, geometry_verified=False,
                              allocation_budget_bytes=rss_limit,next_autosave_boundary=next_boundary)
                atomic(root/f'capacity-{index}.json', capacity)
                atomic(status_path, status)
                stderr = root/f'native-{index}.stderr.jsonl'
                stdout = root/f'native-{index}.stdout.jsonl'
                cursor = 0
                reason = None
                with stderr.open('xb') as err, stdout.open('xb') as out:
                    proc = subprocess.Popen(command, cwd=REPO, stdout=out, stderr=err,
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    tree = ProcessTree(proc)
                    previous_cpu, previous_clock = 0., time.monotonic()
                    while True:
                        # Once exit is observed, the subsequent log read includes all native writes.
                        exited = proc.poll() is not None
                        sample = tree.sample()
                        clock = time.monotonic()
                        cores = max(0., sample['cpu_seconds']-previous_cpu)/max(.001, clock-previous_clock)
                        previous_cpu, previous_clock = sample['cpu_seconds'], clock
                        measured = sample['rss'] + psutil.Process().memory_info().rss
                        # Charge additional UI headroom against the unchanged owned-process guard.
                        charge = measured + 128*MIB
                        available = psutil.virtual_memory().available
                        free = shutil.disk_usage(root).free
                        status.update(updated=time.time(), rss_bytes=measured, guard_charge_bytes=charge,
                                      rss_peak_bytes=max(status['rss_peak_bytes'], measured),
                                      available_ram_bytes=available, disk_free_bytes=free,
                                      native_pid=proc.pid, cpu_seconds_this_session=sample['cpu_seconds'],
                                      cpu_cores_sampled=cores)
                        with stderr.open('rb') as logs:
                            logs.seek(cursor)
                            for line in logs:
                                if not line.endswith(b'\n'):
                                    break
                                cursor += len(line)
                                try:
                                    event = json.loads(line)
                                except (ValueError, UnicodeError):
                                    continue
                                apply_event(status, event)
                                if resident and event.get('event') == 'live-checkpoint':
                                    parent_hash = receive_checkpoint(event, status, root, training,
                                                                     source['game'], seed, parent_hash, ack)
                                if event.get('status') == 'halted':
                                    status['native_error'] = event.get('reason')
                        reason = resource_stop(charge, available, free, rss_limit=rss_limit,protection_only=protection_only)
                        time_reason=deadline_reason(deadline,time.time())
                        if time_reason=='campaign_deadline':reason=time_reason
                        if reason:
                            tree.stop()
                            proc.wait(timeout=10)
                            break
                        if not protection_only and status['state'] == 'training' and (charge > save_watermark or available < 5*GIB):
                            status['stop_requested_reason'] = 'memory_save_watermark' if charge > save_watermark else 'available_ram_save_watermark'
                            request_stop(root)
                        if time_reason=='campaign_deadline_save':
                            status['stop_requested_reason']=time_reason
                            request_stop(root)
                        if (minutes is not None and status['state'] == 'training'
                                and free-status['next_checkpoint_reserve_bytes'] < 50*GIB
                                and not (root/'STOP').exists()):
                            status['stop_requested_reason'] = 'disk_checkpoint_reserve50GiB'
                            request_stop(root)
                        if (root/'STOP').exists():
                            status['stop_requested'] = True
                            status.pop('next_autosave_time', None)
                        atomic(status_path, status)
                        if exited:
                            break
                        time.sleep(2)
                if reason or proc.returncode != 0:
                    status.update(state='stopped' if reason else 'failed',
                                  stage='resource_stop' if reason else 'native_error',
                                  stop_reason=reason or status.get('native_error', f'native_exit_{proc.returncode}'))
                    break
                rows = [json.loads(line) for line in stdout.read_text(encoding='utf-8').splitlines() if line.strip()]
                if not rows or rows[-1].get('status') != 'completed':
                    raise ValueError('Native process exited without a complete receipt')
                receipt = rows[-1]
                saved = read(training/'manifest.json')
                validate_source(saved, seed, source['game'])
                if (horizon is not None and saved['completed_boundary'] > before
                        and saved.get('postflop_schedule', {}).get('horizon') != horizon):
                    raise ValueError('保存后的翻后累计日程与训练请求不一致。')
                if saved['completed_boundary'] != receipt['boundary']:
                    raise ValueError('Receipt and durable manifest disagree')
                last_announced = status['last_saved_iteration']
                if resident:
                    number = receipt['boundary']
                    if (type(number) is not int or number != last_announced or number != status['iteration']
                            or receipt.get('seed') != seed or not (training/'manifest.json').samefile(receipt['manifest'])
                            or receipt.get('last_session') != saved.get('last_session')
                            or saved['raw_proofs'][str(number)]['sha256'] != parent_hash):
                        raise ValueError('Resident receipt differs from the last confirmed checkpoint')
                    # A worker stopped before its first update keeps the previous recovery pointer.
                    confirmed = current_source if number == before else read(status['last_saved_manifest'])
                    if saved != confirmed:
                        raise ValueError('Resident manifest differs from the confirmed generation')
                else:
                    status.update(last_saved_iteration=saved['completed_boundary'],
                                  iteration=max(status['iteration'], saved['completed_boundary']),
                                  additional_iterations=max(status['iteration'], saved['completed_boundary'])-status['initial_iteration'],
                                  last_saved_manifest=str(training/'manifest.json'),
                                  checkpoint_saved=True)
                if (status.get('campaign') and seed==11
                        and saved['completed_boundary']>status.get('resume_seed11_iteration',0)):
                    status.update(resume_seed11_manifest=str(training/'manifest.json'),
                                  resume_seed11_iteration=saved['completed_boundary'])
                native_reason = receipt.get('live_stop_reason')
                if continuous and saved['completed_boundary'] > before:
                    status['last_saved_manifest'] = str(training/f"manifest-{saved['completed_boundary']}.json")
                    atomic(status_path, status)
                    if saved['completed_boundary'] > last_announced:
                        status['retired_checkpoints'] = retire_rolling(training, saved['completed_boundary'])
                if not continue_session(native_reason, before, saved['completed_boundary'],continuous=continuous):
                    status.update(state='stopped' if native_reason else 'completed', stage='saved',
                                  stop_reason=status.get('stop_requested_reason') or (
                                      'capacity_memory_budget' if native_reason in ('capacity_save_watermark','index_save_watermark')
                                      else native_reason or 'target_reached'))
                    break
                atomic(status_path, status)
            else:
                status.update(state='stopped', stage='saved', stop_reason='user_stop')
    except BaseException as exc:
        if proc is not None and proc.poll() is None and tree is not None:
            tree.stop()
        status.update(state='failed', stage='controller_error', stop_reason=str(exc))
    finally:
        status.pop('next_autosave_time', None)
        status.update(updated=time.time())
        atomic(status_path, status)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
