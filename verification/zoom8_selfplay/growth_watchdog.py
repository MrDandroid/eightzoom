"""External guard for the owned campaign parent, including parent-side scoring."""
import json,sys,time,shutil
from pathlib import Path
import psutil
from .corrected_growth import ROOT,BUILD,guard,added
from .readiness_calibration import write_new

def run(pid,created):
    root=psutil.Process(pid)
    if root.create_time()!=created:raise RuntimeError('owned controller PID was reused')
    if 'verification.zoom8_selfplay.corrected_growth' not in root.cmdline():raise RuntimeError('not the owned campaign')
    peak=0;low=2**64;stop=None;identities={(pid,created):root}
    with (ROOT/'parent-watchdog.jsonl').open('x') as out:
        while root.is_running() and root.create_time()==created:
            if (ROOT/'completion.json').exists():break
            for p in list(identities.values()):
                try:
                    for c in p.children(recursive=True):identities.setdefault((c.pid,c.create_time()),c)
                except psutil.NoSuchProcess:pass
            live=[];rss=0
            for (p_id,c_time),p in list(identities.items()):
                try:
                    if p.is_running() and p.create_time()==c_time:rss+=p.memory_info().rss;live.append(p)
                except psutil.NoSuchProcess:pass
            ram=psutil.virtual_memory().available;peak=max(peak,rss);low=min(low,ram)
            stop=guard(now=time.time(),rss=rss,available=ram,free=shutil.disk_usage(ROOT).free,added=added())
            out.write(json.dumps(dict(epoch=time.time(),tree_rss_including_controller=rss,available_ram=ram,owned_processes=len(live),stop=stop))+'\n');out.flush()
            if stop:
                root.suspend()
                for p in root.children(recursive=True):identities.setdefault((p.pid,p.create_time()),p)
                for (p_id,c_time),p in reversed(list(identities.items())):
                    try:
                        if p.is_running() and p.create_time()==c_time:p.kill()
                    except psutil.NoSuchProcess:pass
                break
            time.sleep(.5)
    write_new(ROOT/'parent-watchdog-result.json',dict(stop=stop,peak_tree_rss_including_controller=peak,min_available_ram=low,target_pid=pid,target_created=created,finished_epoch=time.time()))

if __name__=='__main__':run(int(sys.argv[1]),float(sys.argv[2]))
