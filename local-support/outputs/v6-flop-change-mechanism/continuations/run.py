from pathlib import Path
import concurrent.futures,subprocess,hashlib,sys,json,shutil,time
import numpy as np
import psutil
here=Path(__file__).resolve().parent
bundle=Path('E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台')
prev=here.parents[1]/'v6-overlap-attribution-100m/historical'
seeds=[11,22,33]
clusters=32768
deck=436751982237940071
exe=here/'flop_continuations.exe'
def run(seed):
    meta=json.loads((prev/f'seed-{seed}-run.json').read_bytes())
    models=[Path(p) for p in meta['models']]
    raw=[p.parents[2]/('audit-checkpoints' if seed!=11 and i==0 else 'checkpoints')/('checkpoint-'+str(n))/'blueprint.bin' for i,(p,n) in enumerate(zip(models,[7000000,100000000]))]
    fn=here/f'seed-{seed}.bin'
    cmd=[exe,models[1].parents[2]/'setup.json',bundle/'buckets',clusters,deck,fn,*models,*raw]
    with (here/f'seed-{seed}-stdout.json').open('w') as out, subprocess.Popen([str(p) for p in cmd],cwd=here,stdout=out) as p:
        while p.poll() is None:
            if psutil.virtual_memory().available<4*2**30 or shutil.disk_usage(here).free<50*2**30:
                p.kill();raise RuntimeError('resource floor')
            time.sleep(.5)
        assert p.returncode==0
    assert fn.stat().st_size==clusters*5*3*6*8
def ratios(x):
    # [cluster, group, {n,nets}]. Paired delta-method cluster interval for a ratio.
    out=[]
    for g in x.transpose(1,0,2):
        n=g[:,0];values=g[:,1:]/200
        def ci(v):
            r=v.sum()/n.sum()
            s=(v-r*n).std(ddof=1)/np.sqrt(len(n))/n.mean()
            return [float(r),float(r-1.959963985*s),float(r+1.959963985*s)]
        out.append({'visits':int(n.sum()),'bb_per_visit':[ci(values[:,i]) for i in range(5)],'response_diff_late_regret_opp_minus_script':ci(values[:,2]-values[:,0]),'response_diff_early_regret_opp_minus_script':ci(values[:,1]-values[:,0])})
    return out
def score():
    arr=np.array([np.memmap(here/f'seed-{s}.bin',dtype='<i8',mode='r',shape=(clusters,5,3,6)) for s in seeds])
    def pack(a):
        return {key:ratios(a[:,idx].sum(axis=1)) for key,idx in {'script_origins':[0,1,2],'self_7M_origin':[3],'self_100M_origin':[4]}.items()}
    result={'seed':deck,'clusters':clusters,'origin':'two frozen snapshots of current regret policies for all seats or three corrected synthetic opponents','rows':['all common free flop','early ordinary bet to late check','early check to late ordinary bet'],'columns':['script vs shared Hero LC','early regret opponents shared Hero LC','late regret opponents shared Hero LC','all early regret','all late regret'],'by_seed':{s:pack(a) for s,a in zip(seeds,arr)},'pooled':pack(arr.sum(axis=0)),'integrity':{s:json.loads((here/f'seed-{s}-stdout.json').read_bytes()) for s in seeds},'exe_sha256':hashlib.sha256(exe.read_bytes()).hexdigest()}
    (here/'result.json').write_text(json.dumps(result,indent=2),'utf8')
    for name,rs in result['pooled'].items():
        print(name)
        for v in rs[:2]: print(v['visits'],np.round(v['bb_per_visit'],2).tolist(),flush=True)
if __name__=='__main__':
    if '--score' not in sys.argv:
        shutil.copyfile('E:/eightzoom/build/zoom8-rank-diagnostic/release/flop_continuations.exe',exe)
        with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(run,seeds))
    score()

