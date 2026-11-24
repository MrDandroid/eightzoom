"""Monitor each child job and preserve its last committed immutable checkpoint."""
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import subprocess
import time
import psutil

ROOT = Path('E:/eightzoom-selfplay-200bb-v1-20261125')
LOGS = Path('experiments/generated/zoom8-selfplay-v1')
EXE = Path('experiments/generated/sharingan-training-v1/target/release/zoom8_mccfr.exe').resolve()

def save(path, value):
    Path(path).write_bytes((json.dumps(value, indent=2)+'\n').encode())

def job(name, command, seconds=600, environment=None):
    LOGS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    peak = 0
    cpu = 0
    reason = None
    executable_hash = hashlib.sha256(Path(command[0]).read_bytes()).hexdigest()
    with (LOGS/(name+'.stdout.log')).open('xb') as stdout, (LOGS/(name+'.stderr.log')).open('xb') as stderr, (LOGS/(name+'.resources.jsonl')).open('x') as metrics:
        env = os.environ.copy()
        env.update(environment or {})
        proc = subprocess.Popen(list(map(str, command)), stdout=stdout, stderr=stderr, env=env)
        monitor = psutil.Process(proc.pid)
        while proc.poll() is None:
            vm = psutil.virtual_memory()
            disk = psutil.disk_usage(ROOT.anchor)
            try:
                mem = monitor.memory_info()
                clock = monitor.cpu_times()
                peak = max(peak, mem.rss)
                cpu = clock.user+clock.system
            except psutil.NoSuchProcess:
                break
            metrics.write(json.dumps(dict(epoch=time.time(),rss=mem.rss,available_ram=vm.available,free_disk=disk.free,cpu_seconds=cpu))+'\n')
            metrics.flush()
            if vm.available < 4*1024**3:
                reason = 'available_ram_below4GiB'
            elif mem.rss > 20*1024**3:
                reason = 'working_set_above20GiB'
            elif disk.free < 500*1024**3:
                reason = 'E_free_below500GiB'
            elif time.time()-started > seconds:
                reason = 'bounded_job_time'
            if reason:
                proc.kill()
                break
            time.sleep(.5)
        code = proc.wait()
    result = dict(command=list(map(str, command)),executable_sha256=executable_hash,environment_overrides=environment or {},exit_code=code,stop_reason=reason,wall_seconds=time.time()-started,
        sampled_peak_rss=peak,sampled_cpu_seconds=cpu,finished_utc=datetime.now(timezone.utc).isoformat())
    save(LOGS/(name+'.result.json'),result)
    print(json.dumps(result),flush=True)
    return result

if __name__ == '__main__':
    import sys
    target = int(sys.argv[1])
    job('pilot-'+str(target),[EXE,'train',ROOT/'pilot-config.json',ROOT/'pilot',str(target),'120'],seconds=150)
