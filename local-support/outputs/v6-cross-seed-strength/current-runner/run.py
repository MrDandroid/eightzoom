"""Frozen-deal inference only. Leave existing outputs intact. Checks training profile and six archived policy identities."""
import argparse, hashlib, json, shutil, subprocess, time
from pathlib import Path
import psutil
root=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_bytes())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def emit(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def main(mode):
    config_runs=root.parents[1]/'v6-overlap-attribution-100m'/'historical'
    models=[]
    for seed in (11,22,33):
        row=read(config_runs/f'seed-{seed}-run.json')
        for path,h in zip(map(Path,row['models']),row['hashes'],strict=True):
            assert digest(path)==h
            stage=int(path.parent.name)
            which='audit-checkpoints' if seed!=11 and stage==7_000_000 else 'checkpoints'
            ck=path.parents[2]/which/f'checkpoint-{stage}'
            marker=read(ck/'complete.json'); md=read(Path(str(path)+'.export.json'))
            assert md['seed']==marker['seed']==seed and md['iteration']==marker['iteration']==stage
            for key,file in (('checkpoint_sha256','blueprint.bin'),('snapshot_sha256','snapshots.sum'),('preflop_fill_sha256','preflop-fill.bin')):
                assert digest(ck/file)==marker[key]==md[key]
            setup=path.parents[2]/'setup.json';assert digest(setup)==md['config_sha256']==marker['config_sha256']
            cfg=read(setup)
            if not models: canonical=cfg
            assert all(cfg[k]==canonical[k] for k in ('game','sizing','mixed_depth','format','bucket_hashes','schedule'))
            models.append(dict(seed=seed,stage=stage,path=str(path),sha256=h,raw_checkpoint=str(ck),raw_checkpoint_sha256=marker['checkpoint_sha256']))
    folder=root/mode;folder.mkdir(exist_ok=True)
    assert not (folder/'data.bin').exists()
    native=root/'v6_cross_league.exe'
    if not native.exists():shutil.copyfile('E:/eightzoom/build/zoom8-rank-diagnostic/release/v6_cross_league.exe',native)
    if mode=='qa':n=32;deck=612780311648820757
    elif mode=='final':
        assert digest(root.parent/'protocol.json')=='16f32095b7375d44e57061805259c7daa5677638392627f4860ed9e369192d0b'
        qa=read(root/'qa'/'run.json');assert qa['hands']==384*32 and qa['illegal_moves']==qa['settlement_errors']==0
        n=131072;deck=4227764464186434212
    else:raise ValueError(mode)
    inp=folder/'input.json'
    emit(inp,dict(config=str(setup),buckets=canonical['buckets'],models=models,executable_sha256=digest(native)))
    avail=lambda:psutil.virtual_memory().available
    assert avail()>6*2**30 and shutil.disk_usage(folder).free>51*2**30
    rss=0;lowest=avail();start=time.monotonic()
    with (folder/'stderr.txt').open('w') as err,subprocess.Popen([str(native),str(inp),str(n),str(deck),str(folder),'16'],stderr=err) as p:
        proc=psutil.Process(p.pid)
        try:
            while p.poll() is None:
                try: rss=max(rss,proc.memory_info().rss)
                except psutil.NoSuchProcess: continue
                lowest=min(lowest,avail())
                if lowest<4*2**30 or shutil.disk_usage(folder).free<50*2**30:raise RuntimeError('local resource guard')
                time.sleep(.5)
            assert p.returncode==0,(p.returncode,(folder/'stderr.txt').read_text()[-1000:])
        finally:
            if p.poll() is None:p.kill();p.wait()
    meta=read(folder/'run.json')
    assert meta['deck_seed']==deck and meta['clusters']==n and meta['data_sha256']==digest(folder/'data.bin')
    emit(folder/'resource.json',dict(elapsed_secs=time.monotonic()-start,peak_working_set=rss,min_available_ram=lowest,free_disk_after=shutil.disk_usage(folder).free))
    print(mode,meta['hands'],meta['decisions'],meta['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['qa','final']);main(p.parse_args().mode)

