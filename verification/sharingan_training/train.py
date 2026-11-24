"""Original CLI stages, frozen schedule, quiescent immutable checkpoint bundles."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import time
from .job import ROOT,BUCKETS,DEADLINE,job,save

EXE=ROOT/'target/release/sharingan-train-native.exe'
SEEDS=(11,22,33)
STAGES=(16,400,4496,8592,12688,16784,20000)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    config=dict(seeds=SEEDS,stages=STAGES,players=6,stack=10000,bb=100,sb=50,ante=0,straddle=0,rake=0,
        sizing='medium',buckets=[169,200,200,200],store_gb=6,threads=16,
        full_schedule=dict(discount_interval=10,lcfr_until=400,prune_after=200,prune_prob=.95,prune_threshold=-300000000,strategy_interval=10000,avg_after=800),
        snapshot_interval=200,public_source='6a11d9b4e44e4819ed5eacb53552118ed1374f1b',per_stage_job_seconds=1000,
        note='All stage targets have identical upstream scaled_schedule and snapshot interval; no poker algorithm changes.')
    assert all(max(1,t//11520)==1 for t in STAGES)
    (ROOT/'training-freeze.json').open('x').write(json.dumps(config,indent=2)+'\n')
    started=time.time();completed=[]
    for seed in SEEDS:
        work=ROOT/f'seed-{seed}'/'working';work.mkdir(parents=True,exist_ok=False)
        for stage in STAGES:
            if time.time()>DEADLINE-900:save(ROOT/'training-completion.json',dict(stop='reserve_final_15min',completed=completed));return
            command=[EXE,'train','--out',work,'--iters',str(stage),'--players','6','--stack','10000','--sizing','medium','--buckets',BUCKETS,'--mem-gb','6','--seed',str(seed),'--checkpoint-min','0','--eval-min','0']
            if stage!=STAGES[0]:command.append('--resume')
            result=job(f'train-{seed}-{stage}',command,seconds=1000)
            if result['exit_code'] or result['stop_reason']:raise RuntimeError('training stopped: '+str(result))
            events=[json.loads(x) for x in (ROOT/f'train-{seed}-{stage}.stdout.log').read_text().splitlines()if x.startswith('{')]
            assert events and events[-1]['t']==stage and not any(x['full']or x['collisions'] for x in events)
            progress=int((work/'progress.txt').read_text());assert progress==stage
            with (work/'blueprint.bin').open('rb')as f:magic,n,slots=struct.unpack('<8sQQ',f.read(24))
            assert magic==b'PLBP4\0\0\0' and n>0 and slots>0
            destination=ROOT/f'seed-{seed}'/f'it-{stage}';destination.mkdir()
            files=[]
            for name in ('blueprint.bin','config.txt','progress.txt','snapshots.sum'):
                src=work/name
                if src.exists():
                    target=destination/name;shutil.copyfile(src,target)
                    files.append(dict(path=name,bytes=target.stat().st_size,sha256=sha(target)))
            manifest=dict(seed=seed,iterations=stage,infosets=n,slots=slots,
                traversals_cumulative=stage*6,stage_nodes=events[-1]['stage_nodes'],stage_iterations=events[-1]['stage_iterations'],
                stage_wall_seconds=result['wall_seconds'],full_played_training_hands=None,files=files)
            save(destination/'manifest.json',manifest);completed.append(manifest)
            # Native public export loads a separate Store; original checkpoint never overwritten.
            result=job(f'export-{seed}-{stage}',[EXE,'export','--run',destination,'--out',destination/'final.bin'],seconds=120)
            if result['exit_code']:raise RuntimeError('export failed')
            manifest['export_sha256']=sha(destination/'final.bin');manifest['export_bytes']=(destination/'final.bin').stat().st_size
            save(destination/'manifest.json',manifest)
            save(ROOT/'training-completion.json',dict(completed=completed,wall_seconds=time.time()-started,stop=None))


if __name__=='__main__':main()
