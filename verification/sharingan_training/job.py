"""Bounded local jobs with real resource and process logs."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import time
import psutil

ROOT=Path('experiments/generated/sharingan-training-v1')
DEADLINE=datetime.fromisoformat('2026-11-24T15:17:18+00:00').timestamp()
EXE=ROOT/'target/release/pluribus.exe'
BUCKETS=Path('E:/eightzoom-real-v1-20261124/buckets-200')


def save(path,r):Path(path).write_bytes((json.dumps(r,indent=2)+'\n').encode())


def job(name,command,seconds=300,threads=16):
    ROOT.mkdir(parents=True,exist_ok=True);start=time.time();env=os.environ.copy();env['RAYON_NUM_THREADS']=str(threads)
    with (ROOT/(name+'.stdout.log')).open('xb')as out,(ROOT/(name+'.stderr.log')).open('xb')as err,(ROOT/(name+'.resource.jsonl')).open('x')as log:
        p=subprocess.Popen(list(map(str,command)),stdout=out,stderr=err,env=env);process=psutil.Process(p.pid);reason=None;peak=0;cpu=0;last_io=None
        try:
            while p.poll() is None:
                now=time.time();vm=psutil.virtual_memory()
                try:
                    m=process.memory_info();c=process.cpu_times();last_io=process.io_counters()._asdict()
                except psutil.NoSuchProcess:
                    break
                peak=max(peak,m.rss,getattr(m,'peak_wset',0));cpu=c.user+c.system
                log.write(json.dumps(dict(epoch=now,rss=m.rss,peak_native_working_set=getattr(m,'peak_wset',None),available_ram=vm.available,cpu_seconds=cpu,io=last_io))+'\n');log.flush()
                if now>=DEADLINE:reason='two_hour_deadline'
                elif now-start>seconds:reason='job_time_limit'
                elif vm.available<4*1024**3:reason='available_ram_below_4gib'
                elif m.rss>14*1024**3:reason='process_working_set_above_14gib'
                if reason:p.kill();break
                time.sleep(.25)
            code=p.wait(timeout=10)
        finally:
            if p.poll() is None:p.kill();p.wait(timeout=10)
    r=dict(command=list(map(str,command)),threads=threads,exit_code=code,stop_reason=reason,wall_seconds=time.time()-start,
        peak_working_set_bytes=peak,cpu_seconds_last_sample=cpu,process_io_last_sample=last_io,end_utc=datetime.now(timezone.utc).isoformat())
    save(ROOT/(name+'.result.json'),r);print(json.dumps(r),flush=True)
    return r


if __name__=='__main__':
    job('pilot-16',[EXE,'train','--out',ROOT/'pilot','--iters','16','--players','6','--stack','10000','--sizing','medium','--buckets',BUCKETS,'--mem-gb','6','--seed','11','--checkpoint-min','0','--eval-min','0'],seconds=120)
