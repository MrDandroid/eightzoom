"""Run read-only diagnostics on immutable V6 exports; no native training call."""
import argparse,concurrent.futures,gzip,hashlib,importlib.util,json,os,shutil,sys,tempfile,time
from pathlib import Path
OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'v6-overlap-attribution-100m'
spec=importlib.util.spec_from_file_location("overlap_previous",PREVIOUS/'run.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
BIN={
'trace':('driver/street_trace.exe','5724328fe6b440c1a64d2b7d4f550d6b2ae94aec40ed4e27ff7c586073296b52'),
'price':('price/price_audit.exe',None),
}
def run(kind,block,seed,plan,ref):
    rel,h=BIN[kind]
    exe=OUT/rel
    actual=old.filehash(exe)
    if h is not None and h!=actual:raise RuntimeError("binary hash mismatch")
    cfg, models, ids=old.frozen.verify_seed(old.PREV/'training',seed,ref)
    seg=plan['frozen'][block]
    folder=OUT/kind/block
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'seed-{seed}.jsonl.gz'
    if dest.exists():raise RuntimeError(f'prior output: {dest}')
    with tempfile.TemporaryDirectory(dir=folder) as td:
        raw=Path(td)/'data.jsonl'
        start=time.monotonic()
        args=[exe,cfg,old.BUNDLE/'buckets',seg['n'],seg['deck'],raw,*models]
        old.guarded(args,old.BUNDLE)
        with raw.open('rb') as inp,(Path(td)/'data.gz').open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0,compresslevel=1) as dst:
            shutil.copyfileobj(inp,dst,2**20)
        (Path(td)/'data.gz').replace(dest)
        old.write(folder/f'seed-{seed}-run.json',dict(kind=kind,block=block,seed=seed,
            cfg_sha256=old.filehash(cfg),model_sha256=ids,executable_sha256=actual,raw_sha256=old.filehash(raw),
            ledger_sha256=old.filehash(dest),elapsed_s=round(time.monotonic()-start,3)))
        print(kind,block,seed,'completed',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=BIN)
    p.add_argument('block',choices=['replay','holdout'])
    args=p.parse_args()
    assert old.filehash(OUT/'protocol.json')=='65673ea45cbbc33efa047c55cac14b3b5f84523c06af3c1ef8013ff09748c2e1'
    proto=old.read(OUT/'protocol.json')
    ref,_=old.frozen.frozen_code()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda s:run(args.kind,args.block,s,proto,ref),proto['frozen']['seeds']))
