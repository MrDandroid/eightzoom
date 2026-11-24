"""New bounded audit jobs; never imports or invokes the training runner."""
from datetime import datetime, timezone
import json, os, subprocess, time
from pathlib import Path
import psutil

OUT=Path('experiments/generated/sharingan-pipeline-audit-v1')
PUBLISH=Path('experiments/sharingan-pipeline-audit-v1')
DEADLINE=datetime.fromisoformat('2026-11-24T17:16:52+00:00').timestamp()

def save(path,obj):
    Path(path).write_bytes((json.dumps(obj,indent=2)+'\n').encode('utf-8'))

def job(name,cmd,seconds=900):
    OUT.mkdir(parents=True,exist_ok=True)
    assert time.time()<DEADLINE
    env=os.environ.copy();env['RAYON_NUM_THREADS']='16'
    started=time.time();peak=0;cpu=0;reason=None
    with (OUT/f'{name}.stdout.log').open('xb') as stdout,(OUT/f'{name}.stderr.log').open('xb') as stderr,(OUT/f'{name}.resources.jsonl').open('x') as log:
        p=subprocess.Popen(list(map(str,cmd)),stdout=stdout,stderr=stderr,env=env)
        proc=psutil.Process(p.pid)
        while p.poll() is None:
            try:
                m=proc.memory_info();c=proc.cpu_times();vm=psutil.virtual_memory()
                peak=max(peak,m.rss);cpu=c.user+c.system
                log.write(json.dumps(dict(time=time.time(),rss=m.rss,available=vm.available,cpu=cpu))+'\n');log.flush()
            except psutil.NoSuchProcess:break
            if time.time()>=DEADLINE:reason='120minute_deadline'
            elif time.time()-started>=seconds:reason='job_limit'
            elif vm.available<4*1024**3:reason='available_ram_below4GiB'
            if reason:p.kill();break
            time.sleep(.25)
        code=p.wait()
    result=dict(command=list(map(str,cmd)),exit_code=code,reason=reason,seconds=time.time()-started,sampled_peak_rss=peak,sampled_cpu=cpu,new_training=0)
    save(OUT/f'{name}.result.json',result);print(json.dumps(result),flush=True)
    assert code==0 and reason is None,result
    return result
