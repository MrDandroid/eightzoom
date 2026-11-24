"""Attempt2 primary: full-session physical/process counters plus FileObject joins.

Launch target suspended, write pid/thread_id/path JSON, start this collector,
wait ready.session_running=true and matching target_pid, THEN resume target.
This order captures the first target I/O. Collector may wait for target JSON,
but ready.session_running remains false until trace consumer starts.

RAM-hit mmap accesses are invisible. Physical disk bytes and hardfault bytes
are distinct layers and must never be added. Periodic unknown_file classes may
resolve from end-rundown; final summaries preserve raw objects and observed
names. Historical joins assume no unobserved FileObject reuse; conflicting
observed names remain ambiguous. Loss/overflow/decode counters bound claims.
Forced termination bypasses finally; clean up only recorded UUID session.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from . import etw, etw_objects
from .etw import Trace, nt_path, atomic_json
from .etw_objects import Objects


def utc():
    return datetime.now(timezone.utc).isoformat()


def source_hashes():
    paths = [Path(__file__), Path(etw.__file__), Path(etw_objects.__file__)]
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pid-file', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stop-file', '--stop', dest='stop_file', type=Path, required=True)
    parser.add_argument('--ready-file', '--ready', dest='ready_file', type=Path, required=True)
    parser.add_argument('--deadline', default='2026-11-24T11:04:52+00:00')
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--pid-wait-seconds', type=float, default=30)
    args = parser.parse_args()
    if not 1 <= args.interval <= 60 or not 0 < args.pid_wait_seconds <= 120:
        parser.error('interval must be1..60; pid-wait-seconds must be >0 and <=120')
    deadline = min(datetime.fromisoformat(args.deadline.replace('Z', '+00:00')).timestamp(),
                   datetime(2026, 11, 24, 11, 4, 52, tzinfo=timezone.utc).timestamp())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.ready_file.parent.mkdir(parents=True, exist_ok=True)
    a = Objects()
    t = None
    started = None
    reason = 'collector_error'
    ready = {'collector_pid': os.getpid(), 'session_running': False, 'target_pid': None,
             'state': 'waiting_target', 'deadline_epoch': deadline, 'created_utc': utc()}

    def write(kind, **extra):
        row = {'kind': kind, 'utc': utc(), 'epoch': time.time(),
               'coverage_start_epoch': started, **extra}
        if kind == 'window' and args.output.exists() and args.output.stat().st_size >= 64 * 1024 * 1024:
            raise RuntimeError('ETW JSONL reached64MiB window bound')
        with args.output.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')

    def stopped():
        return args.stop_file.exists() or args.stop_file.with_name('STOP').exists()

    def snapshot():
        return {**a.object_snapshot(), 'aggregate': a.snapshot(),
                'trace': t.stats(query=t.started) if t is not None else None}

    try:
        atomic_json(args.ready_file, ready)
        wait_end = min(deadline, time.time() + args.pid_wait_seconds)
        target = None
        while time.time() < wait_end and not stopped():
            try:
                raw = json.loads(args.pid_file.read_text(encoding='utf-8-sig'))
                if int(raw['pid']) <= 0 or int(raw['thread_id']) <= 0:
                    raise ValueError('positive suspended target PID and thread_id required')
                path = nt_path(raw['path'])
                target = raw
                break
            except (FileNotFoundError, json.JSONDecodeError, PermissionError):
                time.sleep(0.05)
        if target is None:
            raise RuntimeError('target JSON unavailable before stop/deadline/wait timeout')
        if stopped() or time.time() >= deadline:
            raise RuntimeError('stop/deadline reached before trace start')
        a.set_target(target['pid'], target['thread_id'], path)
        t = Trace(a)
        t.props.EnableFlags |= 0x02000000  # FileIo end-rundown, no file I/O init spam.
        started = time.time()
        t.start()
        ready.update({'session_running': True, 'target_pid': a.pid, 'state': 'running',
                      'session_name': t.name, 'coverage_start_epoch': started,
                      'coverage_start_utc': datetime.fromtimestamp(started, timezone.utc).isoformat(),
                      'source_sha256': source_hashes()})
        # Write durable start metadata before acknowledging permission to resume.
        write('start', **{k: v for k, v in ready.items() if k != 'coverage_start_epoch'},
              target_thread_id=target['thread_id'], target_nt_path=a.path,
              limitations=__doc__, enable_flags=t.props.EnableFlags,
              collection='fullrun_realtime_object_aggregation',
              bounds={'kernel_buffers_bytes': 8388608, 'target_objects': 1024,
                      'relevant_names': 2048, 'base_maps_each': 16384, 'schemas': 256,
                      'output_window_bytes': 67108864},
              coverage_rule='Target must stay suspended until matching running ready acknowledgement')
        atomic_json(args.ready_file, ready)
        next_write = 0
        while time.time() < deadline and not stopped():
            if t.status is not None or t.callback_errors:
                raise RuntimeError(f'ProcessTrace ended/failed: status={t.status}, error={t.callback_error}')
            if time.monotonic() >= next_write:
                write('window', **snapshot())
                next_write = time.monotonic() + args.interval
            time.sleep(0.1)
        reason = 'deadline' if time.time() >= deadline else 'stop_file'
    except BaseException as exc:
        write('error', error=repr(exc))
        raise
    finally:
        try:
            if t is not None:
                t.stop()  # drains FileRundown before final object/name join
            write('final', **snapshot(), stop_reason=reason, coverage_end_epoch=time.time())
        finally:
            ready.update({'session_running': False, 'state': 'stopped', 'stop_reason': reason,
                          'coverage_end_utc': utc()})
            atomic_json(args.ready_file, ready)


if __name__ == '__main__':
    main()
