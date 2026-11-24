"""Approved-session adapter around the frozen V2 safety watchdog.

The old module's deadline is only changed in this new process, never on disk.
Every guarded job remains serialized, kill-on-close and fail-closed.
"""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from verification.sharingan_large import guard

WORK = Path(__file__).resolve().parents[2]
ROOT = WORK / 'experiments/generated/sharingan-overram-v1'
DATA = Path('E:/eightzoom-overram-v1-20261124')
START = '2026-11-24T07:04:52+00:00'
DEADLINE = '2026-11-24T11:04:52+00:00'


def authorized_deadline():
    return datetime.fromisoformat(DEADLINE).timestamp()


def collector_ready(value, pid):
    return value.get('session_running') is True and value.get('target_pid') == pid


def launch_traced(exe, plan, collector_pid):
    """Native child is suspended until the already-running ETW consumer knows its PID."""
    import psutil
    child = subprocess.Popen([str(exe), 'overram-probe', str(plan)],
                             creationflags=0x00000004)
    empty_job = guard.JobObject()
    resumed = False
    try:
        threads = psutil.Process(child.pid).threads()
        if len(threads) != 1:
            raise RuntimeError('suspended native child has unexpected threads')
        save(ROOT / 'target.json', dict(pid=child.pid, thread_id=threads[0].id,
                                      path=json.loads(Path(plan).read_text(encoding='utf-8'))['path']))
        ready_deadline = min(time.time()+30, authorized_deadline())
        while time.time() < ready_deadline:
            if not psutil.pid_exists(collector_pid):
                raise RuntimeError('ETW collector exited before native resume')
            try:
                value = json.loads((ROOT / 'ETW_READY').read_text(encoding='utf-8'))
                if collector_ready(value, child.pid):
                    break
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(0.05)
        else:
            raise RuntimeError('ETW target acknowledgement timed out')
        guard.append_json(ROOT / 'native-process.jsonl', dict(event='before_resume',
                          utc=guard.utc_now(), pid=child.pid, thread_id=threads[0].id))
        empty_job.resume(child)
        resumed = True
        native = psutil.Process(child.pid)
        while child.poll() is None:
            if time.time() >= authorized_deadline():
                raise RuntimeError('session_deadline')
            if not psutil.pid_exists(collector_pid):
                raise RuntimeError('ETW collector exited during native queries')
            try:
                memory = native.memory_info()._asdict()
                io = native.io_counters()._asdict()
                cpu = native.cpu_times()._asdict()
                guard.append_json(ROOT / 'native-process.jsonl', dict(event='sample',
                    utc=guard.utc_now(), pid=child.pid, memory=memory, process_io=io, cpu=cpu,
                    io_semantics='Windows process I/O counters; mapped hard-fault bytes are separately tracked by ETW, not inferred from these counters'))
            except psutil.NoSuchProcess:
                break
            time.sleep(1)
        code = child.wait(timeout=5)
        guard.append_json(ROOT / 'native-process.jsonl', dict(event='exit',
                          utc=guard.utc_now(), pid=child.pid, returncode=code))
        return code
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        empty_job.close()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def initialize():
    if time.time() >= authorized_deadline():
        raise RuntimeError('approved session deadline already reached')
    if (ROOT / 'session.json').exists():
        raise RuntimeError('existing session must not be reset')
    if DATA.exists():
        raise RuntimeError('data directory already exists')
    ROOT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir()
    session = dict(start_utc=START, deadline_utc=DEADLINE, approved_minutes=240,
                   approval='explicit user approval in current chat',
                   new_allocation_max_bytes=45_000_000_000,
                   e_free_min_bytes=500_000_000_000, ram_available_min_bytes=4*guard.GIB,
                   resource_accounting_root=str(ROOT), default_cache_policy=True,
                   forecast_early_stop=False, extra_api_budget_usd=0)
    save(ROOT / 'session.json', session)
    save(DATA / '.eightzoom-owner.json', dict(session_root=str(ROOT), start_utc=START))
    return session


def run(name, command, max_seconds=None):
    guard.HARD_DEADLINE = authorized_deadline()
    seconds = authorized_deadline() - time.time()
    result = guard.run_job(name, [str(x) for x in command], ROOT, DATA,
                           min(seconds, max_seconds) if max_seconds else seconds)
    save(ROOT / (name + '.summary.json'), result)
    return result


def owned_cleanup(data_dir=DATA, path=None):
    root = Path(data_dir).resolve()
    path = Path(path if path is not None else root / 'dense.plcp')
    if path.name != 'dense.plcp' or path.resolve().parent != root:
        raise ValueError('cleanup target is not the owned dense fixture')
    marker = root / '.eightzoom-owner.json'
    if not marker.is_file():
        raise ValueError('ownership marker missing')
    ownership = json.loads(marker.read_text(encoding='utf-8'))
    if ownership.get('session_root') != str(ROOT):
        raise ValueError('ownership session mismatch')
    if path.is_symlink() or path.is_junction():
        raise ValueError('cleanup target is a link')
    info = dict(path=str(path), existed=path.exists())
    if path.exists():
        info.update(logical_bytes=path.stat().st_size,
                    actual_allocation_bytes=guard.tree_sizes(path.parent)['allocated_bytes'])
        path.unlink()
    info['removed'] = not path.exists()
    return info


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == 'launch-traced':
        raise SystemExit(launch_traced(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])))
    raise SystemExit('Use launch-traced EXE PLAN COLLECTOR_PID')
