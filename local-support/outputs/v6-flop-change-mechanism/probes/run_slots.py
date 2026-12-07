from pathlib import Path
import importlib.util,tempfile,os,csv,json,concurrent.futures
root=Path(__file__).resolve().parent
prev=root.parents[1]/"v6-postflop-overlap-actions"
sp=importlib.util.spec_from_file_location("old",prev/"run_diagnostics.py")
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old);old=old.old
proto=old.read(prev/'protocol.json')['frozen']['holdout']
ref,_=old.frozen.frozen_code()
dest=root/'slots/holdout';dest.mkdir(exist_ok=True)
os.environ['PROBE_SCHEME']='actual'
def one(seed):
    cfg,mods,_=old.frozen.verify_seed(old.PREV/'training',seed,ref)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        p=Path(tmp)/'rows'
        old.guarded([root/'slots/slot_probe.exe',cfg,old.BUNDLE/'buckets',proto['n'],proto['deck'],p,*mods],old.BUNDLE)
        prior={}
        for r in csv.DictReader((root/'holdout'/f'seed-{seed}.tsv').open(encoding='utf8'),delimiter='\t'):
            prior[int(r['key']),int(r['bucket'])]=r
        count=ticks=0
        with (dest/f'seed-{seed}.tsv').open('x',encoding='utf8',newline='') as out:
            wr=csv.writer(out,delimiter='\t',lineterminator='\n')
            wr.writerow(['key','bucket','old_index','count','delta_ticks'])
            for line in p.open('rb'):
                if b'"type":"probe"' not in line:continue
                row=json.loads(line)
                a=row['key'],row['bucket'];before=prior.pop(a)
                assert sum(row['count_by_slot'])==row['sampled'][1][0]==int(before['bet_check'])
                assert sum(row['ticks_by_slot'])==row['delta'][1][0]==int(before['bet_check_delta_ticks'])
                assert row['visits']==int(before['visits'])
                for i,(n,v) in enumerate(zip(row['count_by_slot'],row['ticks_by_slot'])):
                    if n:wr.writerow([*a,i,n,v]);count+=n;ticks+=v
        assert not prior
        print(seed,count,ticks,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(one,[11,22,33]))
