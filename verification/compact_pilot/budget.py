"""Serialized subprocess accounting; no job can silently extend the pilot cap."""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

import psutil


def _now():
    return dt.datetime.now(dt.timezone.utc)


def _save(path, value):
    temp = path.with_suffix('.pending')
    temp.write_bytes((json.dumps(value, indent=2, ensure_ascii=False)+'\n').encode())
    os.replace(temp, path)


def initialize(path, *, max_seconds=28800, development_hours=16, setup_charge_seconds=0,
               started_utc=None, rss_limit_bytes=8*1024**3):
    path=Path(path)
    if path.exists():
        raise RuntimeError('Existing budget must be resumed, never reset')
    path.parent.mkdir(parents=True,exist_ok=True)
    start=dt.datetime.fromisoformat(started_utc) if started_utc else _now()
    _save(path, {'format':'compact-blueprint-resource-budget-v1','started_utc':start.isoformat(),
        'development_deadline_utc':(start+dt.timedelta(hours=development_hours)).isoformat(),
        'maximum_aggregate_subprocess_wall_seconds':max_seconds,
        'setup_charge_seconds':setup_charge_seconds,'setup_charge_is_conservative_not_measured':True,
        'charged_seconds':setup_charge_seconds,'rss_limit_bytes':rss_limit_bytes,'jobs':[]})


@contextlib.contextmanager
def _lock(path):
    import msvcrt
    lock=Path(str(path)+'.lock')
    with lock.open('a+b') as f:
        if f.tell()==0:
            f.write(b'0');f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e:
            raise RuntimeError('Another metered job is active; do not start competing work') from e
        try:
            yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def _kill_tree(pid):
    try:
        process=psutil.Process(pid)
        descendants=process.children(recursive=True)
        for child in reversed(descendants):
            try:child.kill()
            except psutil.Error:pass
        try:process.kill()
        except psutil.Error:pass
        psutil.wait_procs(descendants+[process],timeout=2)
    except psutil.Error:
        pass


def run_job(path, name, command, *, max_seconds, cwd=None):
    path=Path(path).resolve()
    with _lock(path):
        ledger=json.loads(path.read_text(encoding='utf-8'))
        if any(j.get('status') in ('running','controller_error') for j in ledger['jobs']):
            raise RuntimeError('Unreconciled controller job: preserve reservation and reconcile owned process before resuming')
        deadline=dt.datetime.fromisoformat(ledger['development_deadline_utc'])
        remaining=ledger['maximum_aggregate_subprocess_wall_seconds']-ledger['charged_seconds']
        if max_seconds<=0 or max_seconds+2>remaining or (_now()+dt.timedelta(seconds=max_seconds+2))>deadline:
            raise RuntimeError('Job reservation exceeds the frozen remaining budget/development deadline')
        if any(j['name']==name for j in ledger['jobs']):
            raise RuntimeError('Job name already recorded; use a new name, do not overwrite evidence')
        logs=path.parent/'logs';logs.mkdir(exist_ok=True)
        record={'name':name,'command':list(command),'cwd':str(cwd or Path.cwd()),'start_utc':_now().isoformat(),
                'reserved_seconds':max_seconds+2,'status':'running','stop_reason':None}
        ledger['jobs'].append(record)
        # A crashed controller consumes its full reservation until explicitly reconciled.
        ledger['charged_seconds']+=max_seconds+2
        _save(path,ledger)
        began=time.monotonic();cpu_by_pid={};peak=0;proc=None
        try:
            with (logs/(name+'.stdout.txt')).open('wb') as out,(logs/(name+'.stderr.txt')).open('wb') as err:
                proc=subprocess.Popen(command,cwd=cwd,stdout=out,stderr=err)
                record['pid']=proc.pid
                _save(path,ledger)
                while True:
                    rss=0
                    try:
                        root=psutil.Process(proc.pid)
                        for p in [root]+root.children(recursive=True):
                            try:
                                rss+=p.memory_info().rss
                                c=p.cpu_times();cpu_by_pid[p.pid]=max(cpu_by_pid.get(p.pid,0),c.user+c.system)
                            except psutil.Error:pass
                    except psutil.Error:pass
                    peak=max(peak,rss)
                    if proc.poll() is not None:break
                    if time.monotonic()-began>=max_seconds:
                        record['stop_reason']='timeout';_kill_tree(proc.pid);break
                    if rss>ledger['rss_limit_bytes']:
                        record['stop_reason']='rss_limit';_kill_tree(proc.pid);break
                    time.sleep(.05)
                record['exit_code']=proc.wait(timeout=3)
        except BaseException:
            if proc is not None:_kill_tree(proc.pid)
            record['status']='controller_error'
            raise
        finally:
            elapsed=time.monotonic()-began
            record.update(wall_seconds=elapsed,cpu_seconds_sampled_lower_bound=sum(cpu_by_pid.values()),
                peak_tree_rss_bytes_sampled=peak,end_utc=_now().isoformat())
            if record['status']=='running':record['status']='finished'
            ledger['charged_seconds']+=elapsed-(max_seconds+2)
            _save(path,ledger)
        return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ledger',required=True)
    sub=parser.add_subparsers(dest='operation',required=True)
    init=sub.add_parser('init');init.add_argument('--started-utc');init.add_argument('--setup-charge',type=float,default=600)
    run=sub.add_parser('run');run.add_argument('--name',required=True);run.add_argument('--max-seconds',type=float,required=True)
    run.add_argument('--cwd');run.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.operation=='init':
        initialize(args.ledger,started_utc=args.started_utc,setup_charge_seconds=args.setup_charge,
                   rss_limit_bytes=int(min(8*1024**3,max(1,psutil.virtual_memory().available-2*1024**3))))
        print(Path(args.ledger).read_text());return
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    result=run_job(args.ledger,args.name,command,max_seconds=args.max_seconds,cwd=args.cwd)
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(result['exit_code'] or (124 if result['stop_reason'] else 0))


if __name__=='__main__':main()
