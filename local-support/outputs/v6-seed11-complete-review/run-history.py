"""Run seed-11 exact-history intervention and independent full-game replay with local resource guards."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import hashlib,json,sys,shutil,time,subprocess
from pathlib import Path
import psutil
import numpy as np
root=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2)
plan=load(root/'protocol.json')
assert sha(root/'protocol.json')=='6b6b3ca85929ae65c2a4716c99ce20737f6adca357a7b074d8dc7eaf3701d9f2'
exe=root/'driver/v6_seed11_history_probe.exe'
scorer=root/'analysis/score.py'
config=root/'history-input.json'
for f in (exe,scorer,config):assert f.is_file(),str(f)
logdir=root/'logs';logdir.mkdir(exist_ok=True)
def protected():
    avail=psutil.virtual_memory().available; free=shutil.disk_usage(root).free
    if avail<4*2**30 or free<50*2**30:raise RuntimeError(f'guard: available memory {avail}, free disk {free}')
    return avail
def run(label,args):
    protected()
    with (logdir/f'{label}.{time.time_ns()}.log').open('xb') as out,subprocess.Popen([str(x) for x in args],cwd=root,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS) as p:
        pr=psutil.Process(p.pid); peak=0; min_avail=protected();t=time.monotonic()
        try:
            while p.poll() is None:
                min_avail=min(min_avail,protected())
                try:peak=max(peak,pr.memory_info().rss)
                except psutil.NoSuchProcess:pass
                time.sleep(.5)
        finally:
            if p.poll() is None:p.kill();p.wait()
        if p.returncode:raise RuntimeError(f'{label}: {p.returncode}, see {out.name}')
    save(logdir/f'{label}.resource.{time.time_ns()}.json',{'wall_seconds':time.monotonic()-t,'peak_sampled_rss':peak,'min_available_ram':min_avail})
    print(label,round(time.monotonic()-t,1),'s',flush=True)
def sim(stage,mode,section,rules=None):
    output=root/stage; output.mkdir(exist_ok=True)
    seed,n=plan['new_streams'][section]
    if not (output/'run.json').exists():
        if any(output.iterdir()):raise ValueError(f'partial {stage}: review before re-run')
        run(stage,[exe,mode,config,n,seed,output,'5',*([rules] if rules else [])])
    rec=load(output/'run.json')
    assert rec['inputs']==load(config) and rec['deck_seed']==seed and rec['clusters']==n
    assert rec['data_sha256']==sha(output/'data.bin') and rec['histories_sha256']==sha(output/'histories.bin')
    assert rec['hands']==40*n and rec['matchup_shape']==[n,1,5,8] and rec['illegal_actions']==rec['settlement_errors']==0
    if rules:assert rec['rules_sha256']==sha(rules)
    return rec
def lock():
    items=[root/'protocol.json',config,exe,scorer,root/'development/run.json',root/'development/data.bin',root/'development/histories.bin',*sorted((root/'fit').glob('*'))]
    r={p.relative_to(root).as_posix():sha(p) for p in items if p.is_file()}
    path=root/'locked-before-independent-history-test.json'
    if path.exists():assert r==load(path)
    else:
        assert all(not (root/x).exists() for x in ('holdout','replay','results'))
        save(path,r)
def main():
    src=root/'fixture-no-overrides.tsv'
    if not src.exists():src.write_bytes(b'seed\tkey\tbucket\thistory\taction\n')
    nodes=sim('fixture','nodes','fixture')
    replay=sim('fixture-replay','replay','fixture',src)
    x=np.fromfile(root/'fixture-replay/data.bin',dtype='<i4').reshape(-1,14)
    assert np.all(x[:,0]==x[:,1]) and np.all(x[:,0]==x[:,2]) and np.all(x[:,3]==x[:,5])
    assert not x[:,9:].any() and int(x[:,6].sum())==nodes['eligible_nodes']
    sim('development','nodes','history_development')
    if not (root/'fit/fit.json').exists():
        run('fit',[sys.executable,scorer,'fit','--nodes',root/'development/data.bin','--out',root/'fit'])
    lock()
    sim('holdout','nodes','history_holdout')
    sim('replay','replay','history_holdout',root/'fit/rules.tsv')
    lock()
    if not (root/'results/results.json').exists():
        run('score',[sys.executable,scorer,'score','--nodes',root/'holdout/data.bin','--replay',root/'replay/data.bin','--fit',root/'fit','--out',root/'results'])
    print('history score available',flush=True)
if __name__=='__main__':main()
