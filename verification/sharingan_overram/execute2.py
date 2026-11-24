"""Repair only monitoring; query executable, workload and original deadline stay fixed."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from . import attempt2
from .execute import digest


def main():
    c=attempt2.configure();root=attempt2.ROOT
    if (root/'frozen.json').exists():raise RuntimeError('attempt2 frozen, never overwrite/repeat')
    plan=root/'dense-plan.json';exe=attempt2.BASE/'target/release/sharingan-runtime-pilot.exe'
    artifacts=[exe,plan,*[Path(__file__).with_name(x) for x in
        ('guard_adapter.py','attempt2.py','execute2.py','etw_attempt2.py')]]
    c.save(root/'frozen.json',dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        original_deadline_utc=c.DEADLINE,budget_reset=False,
        query_algorithm_and_executable_unchanged=True,first_attempt_evidence=str(attempt2.BASE),
        first_attempt_actual_resource_breach=False,
        repair='bounded whole allocation rescan on transient missing names; from-start FileObject aggregation',
        first_pass_unique_required=9119920,pass2_seconds=1800,
        default_cache_unchanged=True,forecast_early_stop=False,
        native_reserve_seconds=60,
        representativeness='NOT_ESTABLISHED',
        hashes={str(p.relative_to(c.WORK)):digest(p) for p in artifacts}))
    collector=None;trace_job=c.guard.JobObject();result=None;failure=None;shutdown_errors=[]
    stdout=(root/'etw.stdout.log').open('xb');stderr=(root/'etw.stderr.log').open('xb')
    ready=root/'ETW_READY'
    try:
        collector=subprocess.Popen([sys.executable,'-m','verification.sharingan_overram.etw_attempt2',
            '--pid-file',str(root/'target.json'),'--output',str(root/'etw.jsonl'),
            '--stop-file',str(root/'ETW_STOP'),'--ready-file',str(ready),
            '--deadline',c.DEADLINE],stdout=stdout,stderr=stderr,
            stdin=subprocess.DEVNULL,creationflags=0x00000004)
        trace_job.assign(collector);trace_job.resume(collector)
        until=min(time.time()+30,c.authorized_deadline())
        while time.time()<until:
            if collector.poll() is not None:raise RuntimeError('collector exited at startup')
            if ready.exists():break
            time.sleep(.05)
        else:raise RuntimeError('collector initial readiness timeout')
        c.save(root/'collector-process.json',dict(pid=collector.pid))
        print(json.dumps({'event':'attempt2_full_start','collector_launcher_pid':collector.pid}),flush=True)
        result=c.run('full-workload',[sys.executable,'-m','verification.sharingan_overram.attempt2',
            'launch-traced',exe,plan,str(collector.pid)])
        print(json.dumps({'event':'attempt2_full_end','stop_reason':result['stop_reason'],'seconds':result['elapsed_seconds']}),flush=True)
    except BaseException as exc:failure=repr(exc)
    finally:
        (root/'ETW_STOP').touch()
        if collector:
            try:collector.wait(timeout=20)
            except BaseException as exc:
                shutdown_errors.append(repr(exc))
                try:
                    value=json.loads(ready.read_text(encoding='utf-8')) if ready.exists() else {}
                    name=value.get('session_name','')
                    if name.startswith('EightzoomOverram-'):
                        stop=subprocess.run(['logman','stop',name,'-ets'],capture_output=True,timeout=10)
                        c.save(root/'etw-emergency-stop.json',dict(session_name=name,returncode=stop.returncode))
                except BaseException as stop_exc:shutdown_errors.append(repr(stop_exc))
                try:collector.kill();collector.wait(timeout=10)
                except BaseException as kill_exc:shutdown_errors.append(repr(kill_exc))
        try:trace_job.close()
        except BaseException as exc:shutdown_errors.append(repr(exc))
        stdout.close();stderr.close()
        try:cleanup=c.owned_cleanup()
        except BaseException as exc:cleanup=dict(removed=False,error=repr(exc))
        c.save(root/'cleanup.json',cleanup)
        c.save(root/'execution.json',dict(failure=failure,guard_result=result,
            collector_returncode=collector.returncode if collector else None,
            shutdown_errors=shutdown_errors,cleanup=cleanup,
            end_utc=datetime.now(timezone.utc).isoformat(),
            budget_reset=False,weights_downloaded=False,cache_policy_changed=False,training=False))
    return 0 if failure is None and result and not result['stop_reason'] and not shutdown_errors else 1


if __name__=='__main__':raise SystemExit(main())
