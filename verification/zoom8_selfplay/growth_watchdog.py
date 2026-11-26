"""External guard for the owned campaign parent, including parent-side scoring."""
import json,sys,time,shutil,threading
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

def read_completion(path):
    try:return json.loads(path.read_bytes())
    except (FileNotFoundError,json.JSONDecodeError):return None

class DiskSampler:
    """Slow per-file metadata IO must not block deadline/RAM/heartbeat checks."""
    def __init__(self,query):
        self.latest=None;self.error=None;self.started=time.time();self.done=threading.Event()
        def sample():
            vanished=0
            while not self.done.is_set():
                try:
                    self.latest=query()|{'epoch':time.time()};vanished=0
                except FileNotFoundError as e:
                    # Rename/delete of compiler/checkpoint temporaries races a
                    # metadata walk. Retry the entire charge, never count zero
                    # or refresh a stale sample. Persistent loss still fails.
                    vanished+=1
                    if vanished>=5:self.error=str(e);return
                    self.done.wait(.05);continue
                except BaseException as e:self.error=str(e);return
                self.done.wait(.5)
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start()
    def close(self):self.done.set()

def allowed_campaign(args):
    allowed={'verification.zoom8_selfplay.corrected_growth','verification.zoom8_selfplay.growth200k','verification.zoom8_selfplay.growth300k','verification.zoom8_selfplay.growth500k','verification.zoom8_selfplay.capacity1m','verification.zoom8_selfplay.growth1m','verification.zoom8_selfplay.regression_attribution'}
    return bool(allowed.intersection(args))

def run(pid,created,phase=None):
    if phase not in [None,'safety','audit','sentinel','audit-sentinel']:raise ValueError('unknown monitor phase')
    prefix='parent-watchdog' if phase is None else phase+'-watchdog'
    completion_name='audit-completion.json' if phase in ['audit','audit-sentinel'] else 'completion.json'
    stop_name='guard-stop.json' if phase is None else phase+'-guard-stop.json'
    root=psutil.Process(pid)
    if root.create_time()!=created:raise RuntimeError('owned controller PID was reused')
    if not allowed_campaign(root.cmdline()):raise RuntimeError('not the owned campaign')
    # A controller-spawned watchdog and its venv shim must outlive stopping
    # that controller. Otherwise it can kill itself and leave root suspended.
    own=psutil.Process();protected={(p.pid,p.create_time()) for p in [own,*own.parents()] if p.pid!=pid}
    peak=0;low=2**64;stop=None;identities={(pid,created):root}
    budget=json.loads((ROOT/'budget.json').read_bytes()) if (ROOT/'budget.json').exists() else {}
    sampler=DiskSampler(lambda:dict(added=added(),free=shutil.disk_usage(ROOT).free))
    with (ROOT/(prefix+'.jsonl')).open('x') as out:
        while root.is_running() and root.create_time()==created:
            disk=sampler.latest or dict(added=budget.get('prior_allocated_bytes',0)+(1<<30),free=budget.get('disk_min',80<<30),epoch=sampler.started)
            disk_age=time.time()-disk['epoch']
            io_problem=('disk sample failure: '+sampler.error) if sampler.error else 'disk sample stale60s' if disk_age>60 else None
            completion_stop=None
            completion=read_completion(ROOT/completion_name)
            if completion is not None:
                # A late publication must not bypass the last deadline poll.
                completion_stop=io_problem or guard(now=completion['epoch'],rss=peak,available=low,free=disk['free'],added=disk['added'])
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
            disk_free=disk['free'];disk_added=disk['added']
            stop=completion_stop or io_problem or guard(now=time.time(),rss=rss,available=ram,free=disk_free,added=disk_added)
            out.write(json.dumps(dict(epoch=time.time(),tree_rss_including_controller=rss,available_ram=ram,owned_processes=len(live),
                added_bytes=disk_added,free_disk=disk_free,disk_sample_age_seconds=disk_age,disk_sample_pending=sampler.latest is None,stop=stop))+'\n');out.flush()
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
                write_new(ROOT/stop_name,stop_verdict(stop,completed,prior,stage=protocol.get('target_stage',200000)))
                root.suspend()
                for p in root.children(recursive=True):identities.setdefault((p.pid,p.create_time()),p)
                for p_id,c_time in stop_order(list(identities),protected,(pid,created)):
                    p=identities[p_id,c_time]
                    try:
                        if p.is_running() and p.create_time()==c_time:p.kill()
                    except psutil.NoSuchProcess:pass
                break
            time.sleep(.5)
    sampler.close()
    write_new(ROOT/(prefix+'-result.json'),dict(stop=stop,peak_tree_rss_including_controller=peak,min_available_ram=low,target_pid=pid,target_created=created,finished_epoch=time.time()))

if __name__=='__main__':run(int(sys.argv[1]),float(sys.argv[2]))
