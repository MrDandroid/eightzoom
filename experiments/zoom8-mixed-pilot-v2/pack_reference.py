"""Pack a real reference recovery point and learned export, preselecting the first training seed."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent/'generated'/HERE.name


def sha(stream):
    return hashlib.file_digest(stream,'sha256').hexdigest()


def pack(output):
    arm=json.loads((STUDY/'bind.json').read_bytes())['seeds']['11']
    job=Path(arm['config']).parents[1]
    recovery=job/'checkpoints/checkpoint-65536'
    policy=Path(arm['late'])
    meta=Path(str(policy)+'.export.json')
    marker=json.loads((recovery/'complete.json').read_bytes())
    export=json.loads(meta.read_bytes())
    entries={str(p.relative_to(job)).replace('\\','/'):p for p in
             (job/'setup.json',job/'checkpoints/config.json',recovery/'complete.json',
              recovery/'blueprint.bin',recovery/'snapshots.sum',policy,meta)}
    hashes={}
    for name,p in entries.items():
        with p.open('rb') as f:
            hashes[name]=sha(f)
    if (marker['iteration']!=65536 or marker['rules']!='zoom8-mixed-depth-v2' or
        marker['checkpoint_sha256']!=hashes['checkpoints/checkpoint-65536/blueprint.bin'] or
        marker['snapshot_sha256']!=hashes['checkpoints/checkpoint-65536/snapshots.sum'] or
        marker['config_sha256']!=hashes['setup.json'] or hashes['setup.json']!=hashes['checkpoints/config.json'] or
        export['iteration']!=262144 or export['policy_sha256']!=hashes[policy.name]):
        raise ValueError('reference checkpoint or inference export is invalid')
    receipt=dict(profile='zoom8-mixed-depth-v2',seed=11,checkpoint=65536,trained_policy=262144,
                 seed_selection='first numerical seed fixed in advance',sha256=hashes)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in entries.items():
            z.write(p,'seed-11/'+name)
        z.writestr('reference.json',json.dumps(receipt,indent=2)+'\n')
        z.writestr('README.txt','''eightzoom V2 · 每席独立 50–300BB · 种子 11
seed-11 内含 65,536 次的真实恢复点及原本训练到 262,144 次的推理策略。
解压后，在另行下载的 V2 训练包根目录打开 PowerShell。指向此处的 seed-11 目录：
python -B tool/mixed_run.py status --run <seed-11目录>
python -B tool/mixed_run.py train --profile v2 --run <seed-11目录> --seed 11 --planned 262144 --target 262144 --threads 0
多线程更新有先后差异。要采用不同总训练日程，请在新的运行目录初始化。
''')
    with zipfile.ZipFile(output) as z:
        for name,expected in hashes.items():
            with z.open('seed-11/'+name) as stream:
                if sha(stream)!=expected:
                    raise ValueError(f'archive mismatch: {name}')
    with output.open('rb') as f:
        return dict(sha256=sha(f),bytes=output.stat().st_size,**{k:receipt[k] for k in ('seed','checkpoint','trained_policy')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    print(json.dumps(pack(parser.parse_args().output)))
