"""Run the frozen six checkpoints sequentially and bind their exact exports for the evaluator."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GENERATED=HERE.parent/'generated'
NATIVE=ROOT/'learning/zoom8_mccfr/target/release/zoom8_mccfr.exe'
OPERATOR=ROOT/'verification/zoom8_selfplay/mixed_run.py'
BUCKETS=ROOT.parents[1]/'data/eightzoom-real-v1-20261124/buckets-200'


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def publish(path,obj):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def run(out,spec,design,trainer):
    t=json.loads(spec.read_bytes())
    if digest(design)!=t['holdout_design_sha256']:
        raise ValueError('wrong holdout design')
    out.mkdir(parents=True,exist_ok=True)
    identity=dict(trial_sha256=digest(spec),trainer_sha256=digest(trainer))
    pre=out/'inputs.json'
    if pre.exists():
        if json.loads(pre.read_bytes())!=identity:
            raise ValueError('configuration or trainer changed during this run')
    else:
        publish(pre,identity)
    native=out/'zoom8_mccfr.exe'
    if not native.exists():
        with trainer.open('rb') as src,native.open('xb') as dst:
            shutil.copyfileobj(src,dst)
    if digest(native)!=identity['trainer_sha256']:
        raise ValueError('private pilot executable differs from frozen trainer')
    bind=dict(early_iteration=t['early_iteration'],late_iteration=t['late_iteration'],seeds={})
    start=time.monotonic()
    for s in t['seeds']:
        job=out/f'seed-{s}'
        arm=dict(config=str(job/'checkpoints/config.json'))
        for label in ('early','late'):
            n=t[label+'_iteration']
            policy=job/f'policy-{n}.bin'
            if not policy.is_file():
                print(f'Starting seed {s} {n} iterations',flush=True)
                cmd=[sys.executable,OPERATOR,'train','--trainer',native,'--run',job,'--buckets',BUCKETS,
                     '--profile',t['profile'].rsplit('-',1)[1],'--seed',str(s),'--planned',str(t['planned_iterations']),'--target',str(n),
                     '--threads',str(t['threads']),'--store-gb',str(t['store_gb_decimal'])]
                subprocess.run(cmd,check=True)
                subprocess.run([sys.executable,OPERATOR,'export','--run',job,'--trainer',native,
                                '--iteration',str(n),'--output',policy],check=True)
            if not policy.is_file():
                raise ValueError(f'missing {policy}')
            arm[label]=str(policy)
        bind['seeds'][str(s)]=arm
    if digest(native)!=identity['trainer_sha256']:
        raise ValueError('trainer binary changed')
    publish(out/'bind.json',bind)
    publish(out/'run.json',dict(**identity,wall_seconds=time.monotonic()-start,bind_sha256=digest(out/'bind.json')))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=GENERATED/HERE.name)
    a.add_argument('--trial',type=Path,default=HERE/'trial.json')
    a.add_argument('--design',type=Path,default=GENERATED/'zoom8-mixed-holdout-v1/design.json')
    a.add_argument('--trainer',type=Path,default=NATIVE)
    params=a.parse_args()
    run(params.out.resolve(),params.trial,params.design,params.trainer)
