from pathlib import Path
import argparse, concurrent.futures, os, gzip, hashlib, json, shutil, subprocess, struct, sys, time
import numpy as np
import psutil
OUT=Path(__file__).resolve().parent
RESULTS=OUT
ORIG=OUT.parents[1]/'v6-overlap-attribution-100m'
BUNDLE=Path('E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台')
SEEDS=[11,22,33]
FIELDS=['rank_price_tree','categorical_spend_budget','synthetic_stochastic_lag']
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fileprep(seed):
    run=read(ORIG/'historical'/f'seed-{seed}-run.json')
    paths=[Path(x) for x in run['models']]
    assert [sha(p) for p in paths]==run['hashes']
    cfg=paths[-1].parents[2]/'setup.json'
    assert read(cfg)['seed']==seed
    return cfg,paths
def evaluate(seed,name,n,deck):
    folder=RESULTS/name;folder.mkdir(parents=True,exist_ok=True)
    ledger=folder/f'raw-{seed}.jsonl'; archive=folder/f'raw-{seed}.jsonl.gz'
    cfg, paths=fileprep(seed)
    args=[OUT/'street_audit.exe',cfg,BUNDLE/'buckets',n,deck,ledger,*paths]
    assert not ledger.exists() and not archive.exists()
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('ZOOM8_')}
    start=time.perf_counter()
    with (folder/f'stderr-{seed}.txt').open('wb') as err,subprocess.Popen(list(map(str,args)),cwd=BUNDLE,stdout=err,stderr=err,env=env,creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        while proc.poll() is None:
            if psutil.virtual_memory().available<4*2**30 or shutil.disk_usage(RESULTS).free<50*2**30:
                proc.kill();proc.wait();raise RuntimeError('resource floor')
            time.sleep(.5)
        assert proc.returncode==0,(proc.returncode,seed)
    arr=np.empty((8,n,3,8),np.int32); rake=np.empty((2,n,3,8),np.int32)
    seen=np.zeros((8,n,3),bool); summ={}; ids={}
    with ledger.open('rb') as f:
        first=json.loads(next(f));assert first['deck_seed']==deck and first['clusters_per_field']==n
        assert first['configuration']['seed']==seed and first['model_sha256']==dict(zip(map(str,paths),map(sha,paths))) and first['arms']==[f'M{k}' for k in range(8)]
        for line in f:
            x=json.loads(line)
            if x['type']=='cluster':
                k,c,j=x['arm'],x['cluster'],x['field']
                assert not seen[k,c,j]
                seen[k,c,j]=True; arr[k,c,j]=x['returns_ticks']
                if k in (0,7): rake[int(k==7),c,j]=x['rake_ticks']
            elif x['type']=='summary':
                k=int(x['arm'][1:]); assert x['accepted'] and x['complete_hands']==n*24 and x['illegal_count']==x['conservation_failures']==0
                summ[k]=x['audited']
            elif x['type']=='model_integrity':ids[x['arm']]=x['sha256'];assert x['unchanged_after_evaluation']
    assert ids==first['model_sha256'] and seen.all() and len(summ)==8
    np.savez_compressed(folder/f'seed-{seed}.npz',pay=arr,rake=rake)
    if name=='historical':
        mask=np.zeros((2,n,3),bool)
        with gzip.open(ORIG/'historical'/f'seed-{seed}.jsonl.gz','rb') as f:
            for line in f:
                if b'"type":"cluster"' not in line or (b'"arm":"LL"' not in line and b'"arm":"LC"' not in line): continue
                x=json.loads(line);j=FIELDS.index(x['field']);c=x['cluster'];k=int(x['arm']=='LL')
                assert not mask[k,c,j] and np.array_equal(arr[7*k,c,j],x['returns_ticks']) and np.array_equal(rake[k,c,j],x['rake_ticks']), (seed,k,c,j)
                mask[k,c,j]=True
        assert mask.all()
    with ledger.open('rb') as inp,archive.open('xb') as dest,gzip.GzipFile(fileobj=dest,mode='wb',compresslevel=1,mtime=0) as z: shutil.copyfileobj(inp,z,2**20)
    with gzip.open(archive,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==sha(ledger)
    ledger.unlink()
    (folder/f'seed-{seed}-checks.json').write_text(json.dumps(dict(audits=summ,deck=deck,n=n,elapsed=time.perf_counter()-start),indent=2),'utf8')
    print(name,seed,summ[0],summ[7],flush=True)
def interval(x):
    t=x.mean(); d=x.std(ddof=1)/np.sqrt(len(x))*1.95996398454
    return [t,t-d,t+d]
def street_stats(x): # mask, deal, seed/fields/positions
    val=x.reshape(8,x.shape[1],-1).mean(axis=2)*.5
    effects=[]
    for bit in [1,2,4]:
        slices=[]
        for mask in range(8):
            if mask & bit:continue
            slices.append((val[mask|bit]-val[mask])*(1/6 if mask.bit_count()==1 else 1/3))
        effects.append(sum(slices))
    assert np.allclose(sum(effects),val[7]-val[0])
    return dict(total=interval(val[7]-val[0]),flop=interval(effects[0]),turn=interval(effects[1]),river=interval(effects[2]))
def summarize(name):
    folder=RESULTS/name
    arr=[np.load(folder/f'seed-{seed}.npz')['pay'] for seed in SEEDS]
    output={}
    for label,a in [*zip(map(str,SEEDS),arr),('pooled',np.concatenate(arr,axis=-1))]:
        output[label]={'all':street_stats(a),'fields':{f:street_stats(a[:,:,j,:]) for j,f in enumerate(FIELDS)}}
    (folder/'street-factors.json').write_text(json.dumps(output,indent=2),'utf8')
    print('results',name,[(s,output[s]['all']) for s in output],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=OUT,help='Unoccupied directory for new per-hand observations')
    parser.add_argument('--summary-only',action='store_true',help='Recompute intervals from existing independent-deck arrays')
    args=parser.parse_args()
    RESULTS=args.results.resolve()
    for name,n,seed in [('historical',65536,8702137846199065314),('fresh',32768,5387216490377541983)]:
        if not args.summary_only:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(lambda s:evaluate(s,name,n,seed),SEEDS))
        summarize(name)
