"""Partial-window ETW + lifetime process counters, no strategy or network calls."""
from datetime import datetime,timezone
import json
import time
import psutil
from .network import ROOT,DATA,DEADLINE,save
from .reused_etw.etw import Trace,nt_path
from .reused_etw.etw_objects import Objects


def main():
    found=[]
    for p in psutil.process_iter(['name','cmdline']):
        if p.info['name']=='sharingan-real-native.exe' and 'drive'in(p.info['cmdline']or[]):found.append(p)
    if len(found)!=1:raise RuntimeError('exactly one active real drive required')
    process=found[0];a=Objects();a.set_target(process.pid,process.threads()[0].id,nt_path(str(DATA/'real-range-cache.plcp')))
    trace=Trace(a);trace.props.EnableFlags|=0x02000000
    start=time.time();last=0
    def write(kind,**data):
        with (ROOT/'real-etw.jsonl').open('a',encoding='utf-8')as f:f.write(json.dumps(dict(kind=kind,epoch=time.time(),**data))+'\n')
    try:
        trace.start();save(ROOT/'real-etw-session.json',dict(pid=process.pid,session=trace.name,start_epoch=start,deadline=DEADLINE,partial_window=True))
        while time.time()<DEADLINE and process.is_running()and not(ROOT/'coordinator-exit.json').exists():
            if trace.status is not None or trace.callback_errors:raise RuntimeError('trace failure')
            if time.monotonic()-last>=3:
                write('window',aggregate=a.snapshot(),objects=a.object_snapshot(),trace=trace.stats(),memory=process.memory_info()._asdict(),cpu=process.cpu_times()._asdict(),process_io=process.io_counters()._asdict())
                last=time.monotonic()
            time.sleep(.2)
    except psutil.NoSuchProcess:pass
    finally:
        trace.stop();write('final',aggregate=a.snapshot(),objects=a.object_snapshot(),trace=trace.stats(query=False),partial_window=True,coverage_start_epoch=start)
        save(ROOT/'real-etw-stopped.json',dict(session=trace.name,stopped=True,end_epoch=time.time()))


if __name__=='__main__':main()
