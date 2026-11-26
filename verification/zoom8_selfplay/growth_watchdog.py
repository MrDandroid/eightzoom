"""External guard for the owned campaign parent, including parent-side scoring."""
import json,sys,time,shutil
from pathlib import Path
import psutil
from .corrected_growth import ROOT,BUILD,guard,added
from .readiness_calibration import write_new

def stop_order(owned,protected,root):
    if root not in owned:raise ValueError('owned controller missing')
    return [i for i in reversed(owned) if i!=root and i not in protected]+[root]

def stop_verdict(reason,completed,prior,stage=200000):
    return dict(conclusion='INCONCLUSIVE',reason='resource/deadline stop: '+str(reason),
        **{f'completed{stage//1000}kseeds':sorted(completed)},
        prior_provisional_conclusion=prior.get('conclusion'),provisional_pass_overridden=True)

def run(pid,created):
    root=psutil.Process(pid)
    if root.create_time()!=created:raise RuntimeError('owned controller PID was reused')
    allowed={'verification.zoom8_selfplay.corrected_growth','verification.zoom8_selfplay.growth200k','verification.zoom8_selfplay.growth300k'}
    if not allowed.intersection(root.cmdline()):raise RuntimeError('not the owned campaign')
    # A controller-spawned watchdog and its venv shim must outlive stopping
    # that controller. Otherwise it can kill itself and leave root suspended.
    own=psutil.Process();protected={(p.pid,p.create_time()) for p in [own,*own.parents()] if p.pid!=pid}
    peak=0;low=2**64;stop=None;identities={(pid,created):root}
    with (ROOT/'parent-watchdog.jsonl').open('x') as out:
        while root.is_running() and root.create_time()==created:
            completion_stop=None
            if (ROOT/'completion.json').exists():
                # A late publication must not bypass the last deadline poll.
                completion=json.loads((ROOT/'completion.json').read_bytes())
                completion_stop=guard(now=completion['epoch'],rss=peak,available=low,free=shutil.disk_usage(ROOT).free,added=added())
                if completion_stop is None:break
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
            stop=completion_stop or guard(now=time.time(),rss=rss,available=ram,free=shutil.disk_usage(ROOT).free,added=added())
            out.write(json.dumps(dict(epoch=time.time(),tree_rss_including_controller=rss,available_ram=ram,owned_processes=len(live),stop=stop))+'\n');out.flush()
            if stop:
                completed=[]
                for file in ROOT.glob('lineage-*.json'):
                    try:
                        value=json.loads(file.read_bytes())
                        if value.get('passed'):completed.append(int(file.stem.removeprefix('lineage-')))
                    except (OSError,ValueError):pass
                try:prior=json.loads((ROOT/'result.json').read_bytes())
                except (OSError,ValueError):prior={}
                protocol=json.loads((ROOT/'protocol-initial.json').read_bytes()) if (ROOT/'protocol-initial.json').exists() else {}
                write_new(ROOT/'guard-stop.json',stop_verdict(stop,completed,prior,stage=protocol.get('target_stage',200000)))
                root.suspend()
                for p in root.children(recursive=True):identities.setdefault((p.pid,p.create_time()),p)
                for p_id,c_time in stop_order(list(identities),protected,(pid,created)):
                    p=identities[p_id,c_time]
                    try:
                        if p.is_running() and p.create_time()==c_time:p.kill()
                    except psutil.NoSuchProcess:pass
                break
            time.sleep(.5)
    write_new(ROOT/'parent-watchdog-result.json',dict(stop=stop,peak_tree_rss_including_controller=peak,min_available_ram=low,target_pid=pid,target_created=created,finished_epoch=time.time()))

if __name__=='__main__':run(int(sys.argv[1]),float(sys.argv[2]))
