"""Exercise the packaged Windows trainer from two locations, without any developer binary path."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def exercise(bundle, root,profile='v1'):
    base=Path(__file__).resolve().parents[1]/'generated'
    root=root.resolve()
    if root==base or not root.is_relative_to(base.resolve()):
        raise ValueError('choose a fresh child of experiments/generated')
    root.mkdir(exist_ok=False)
    original=root/'server original'
    relocated=root/'server relocated'
    subprocess.run([sys.executable,base.parents[1]/'scripts/mixed_bundle.py','verify',bundle],check=True)
    with zipfile.ZipFile(bundle) as z:
        z.extractall(original)
    def invoke(where,action,job,*options):
        cmd=[sys.executable,where/'tool/mixed_run.py',action,'--run',job,*map(str,options)]
        subprocess.run(cmd,cwd=where,check=True)

    seed=718
    args=('--seed',seed,'--planned',1024,'--threads',1,'--store-gb',.4)
    if profile!='v1':
        args+=('--profile',profile)
    job=original/'operator job'
    invoke(original,'train',job,*args,'--target',256)
    # Both directories belong exclusively to this exercise; reject path substitutions.
    if original.resolve().parent!=root or relocated.parent!=root or relocated.exists():
        raise ValueError('unexpected relocation destination')
    original.rename(relocated)
    if original.exists():
        raise AssertionError('original package still accessible')
    restored=relocated/'operator job'
    invoke(relocated,'train',restored,*args,'--target',1024)
    invoke(relocated,'export',restored,'--output',restored/'restored.bin')
    direct=relocated/'direct job'
    invoke(relocated,'train',direct,*args,'--target',1024)
    invoke(relocated,'export',direct,'--output',direct/'direct.bin')
    return verify_outputs(bundle,root,profile)


def verify_outputs(bundle,root,profile):
    relocated=root/'server relocated'
    restored=relocated/'operator job'
    direct=relocated/'direct job'
    if (root/'server original').exists():
        raise ValueError('original package remains accessible')
    checkpoint=Path('checkpoints/checkpoint-1024')
    comparisons={}
    for kind in ('blueprint.bin','snapshots.sum'):
        left,right=restored/checkpoint/kind,direct/checkpoint/kind
        value=hash_file(left)
        if value!=hash_file(right):
            raise ValueError(f'{kind} changed after transfer')
        comparisons[kind]=value
    # Parallel reconstruction of an open-addressed index can change the serialized row order.
    # Verify every keyed output cell against its raw sources, regardless of record ordering.
    reference=Path(__file__).resolve().parents[2]/'verification/mixed_stack_v1/policy_equivalence.py'
    proof=root/'canonical-outputs.json'
    subprocess.run([sys.executable,reference,direct/'direct.bin',restored/'restored.bin','--sources',
                    direct/checkpoint,restored/checkpoint,'--result',proof],check=True)
    equality=json.loads(proof.read_bytes())
    if not equality['accepted']:
        raise ValueError('exported weights differ')
    result=dict(profile='zoom8-mixed-depth-'+profile,seed=718,stages=[256,1024],threads=1,
                from_old_location_available=False,equal_sha256=comparisons,bundle_sha256=hash_file(bundle),
                export_rows=equality['exports']['compared_rows'], canonical_sha256=equality['exports']['canonical_sha256'][0],
                export_bytes_identical=hash_file(direct/'direct.bin')==hash_file(restored/'restored.bin'))
    with (root/'receipt.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--profile',choices=('v1','v2'),default='v1')
    parser.add_argument('--verify-existing',action='store_true')
    a=parser.parse_args()
    run=verify_outputs if a.verify_existing else exercise
    print(json.dumps(run(a.bundle.resolve(),a.output.resolve(),a.profile),indent=2))
