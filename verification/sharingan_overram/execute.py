"""Execute the frozen approved workload once; no forecast-based stopping."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from verification.sharingan_large import guard
from .control import ROOT, DATA, WORK, DEADLINE, authorized_deadline, run, save, owned_cleanup


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if (ROOT/'frozen.json').exists():
        raise RuntimeError('frozen experiment may not be repeated or overwritten')
    plan_path = ROOT/'dense-plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    plan['hard_deadline_unix_ms'] = int((authorized_deadline()-60)*1000)
    plan['pass2_seed'] = plan.pop('second_seed',2026112402)
    plan['pass2_min_seconds'] = 1800
    plan['tiny_test'] = False
    save(plan_path,plan)
    exe=ROOT/'target/release/sharingan-runtime-pilot.exe'
    artifacts=[exe, WORK/'verification/sharingan_runtime/runner/src/overram.rs',
               WORK/'verification/sharingan_overram/etw.py',
               WORK/'verification/sharingan_overram/control.py',
               WORK/'verification/sharingan_overram/execute.py',plan_path]
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        deadline_utc=DEADLINE,native_deadline_reserve_seconds=60,
        first_pass_required_unique_pages=9119920,probability_page_bytes=4096,
        first_pass_seed=plan['seed'],second_pass_seed=plan['pass2_seed'],
        second_pass_min_seconds=1800,second_pass_coverage_requirement='global-domain independent random order, not a second complete sweep',
        p95_limit_ns=1_000_000_000,p99_limit_ns=3_000_000_000,
        resource_policy='frozen V2 watchdog; 4GiB available RAM, 500GB E free, 45GB new allocation, 2GiB child-tree RSS conservative extra guard',
        no_forecast_stop=True,cache_policy='Windows default; no purge, hints, standby/pagefile changes, page locking or sequential prewarm',
        existing_cache='file was generated and 1039 selected rows independently decoded; no cold-cache claim',
        attribution='private fullrun real-time ETW, cumulative delivery-time windows; process I/O counters and global device counters kept separate',
        representation_gate='NOT_ESTABLISHED: synthetic uniform present-key hits and 64-action rows do not establish real-model gameplay access distribution',
        hashes={str(p.relative_to(WORK)):digest(p) for p in artifacts})
    save(ROOT/'frozen.json',frozen)
    job=guard.JobObject(); collector=None; result=None; cleanup=None; failure=None
    out=(ROOT/'etw.stdout.log').open('xb'); err=(ROOT/'etw.stderr.log').open('xb')
    ready_path=ROOT/'ETW_READY'
    try:
        collector=subprocess.Popen([sys.executable,'-m','verification.sharingan_overram.etw',
            '--pid-file',str(ROOT/'target.json'),'--output',str(ROOT/'etw.jsonl'),
            '--stop-file',str(ROOT/'ETW_STOP'),'--ready-file',str(ready_path),
            '--deadline',DEADLINE,'--interval','5'],stdout=out,stderr=err,
            stdin=subprocess.DEVNULL,creationflags=0x00000004)
        job.assign(collector);job.resume(collector)
        while time.time()<authorized_deadline():
            if collector.poll() is not None:
                raise RuntimeError('ETW collector failed during startup')
            if ready_path.exists() and json.loads(ready_path.read_text()).get('session_running'):
                break
            time.sleep(.05)
        else:raise RuntimeError('session_deadline')
        save(ROOT/'collector-process.json',dict(pid=collector.pid,start_utc=datetime.now(timezone.utc).isoformat()))
        print(json.dumps({'event':'full_workload_start','collector_pid':collector.pid,'deadline':DEADLINE}),flush=True)
        result=run('full-workload',[sys.executable,'-m','verification.sharingan_overram.control',
            'launch-traced',exe,plan_path,str(collector.pid)])
        print(json.dumps({'event':'full_workload_end','stop_reason':result['stop_reason'],'seconds':result['elapsed_seconds']}),flush=True)
    except BaseException as exc:
        failure=repr(exc)
        print(json.dumps({'event':'exception','error':failure}),flush=True)
    finally:
        (ROOT/'ETW_STOP').touch()
        if collector:
            try:collector.wait(timeout=20)
            except subprocess.TimeoutExpired:
                # Only this experiment's UUID trace is eligible for emergency stop.
                ready=json.loads(ready_path.read_text()) if ready_path.exists() else {}
                name=ready.get('session_name','')
                if name.startswith('EightzoomOverram-'):
                    emergency=subprocess.run(['logman','stop',name,'-ets'],capture_output=True,timeout=10)
                    save(ROOT/'etw-emergency-stop.json',dict(session_name=name,returncode=emergency.returncode))
                collector.kill();collector.wait(timeout=10)
        job.close();out.close();err.close()
        try:cleanup=owned_cleanup()
        except BaseException as exc:cleanup=dict(removed=False,error=repr(exc))
        save(ROOT/'cleanup.json',cleanup)
        save(ROOT/'execution.json',dict(failure=failure,guard_result=result,
            collector_returncode=collector.returncode if collector else None,
            cleanup=cleanup,end_utc=datetime.now(timezone.utc).isoformat(),
            weights_downloaded=False,cache_policy_changed=False,training=False))
    return 0 if failure is None and result and not result['stop_reason'] else 1


if __name__=='__main__':
    raise SystemExit(main())
