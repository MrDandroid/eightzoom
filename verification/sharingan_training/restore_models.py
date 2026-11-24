"""Verify and restore published immutable checkpoint bundles. Never trains."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);p.add_argument('--seed',type=int,choices=(11,22,33));p.add_argument('--iterations',type=int);a=p.parse_args()
    root=Path('experiments/sharingan-training-v1');target=Path(a.destination).resolve();target.mkdir(parents=True,exist_ok=False)
    bundles=json.loads((root/'model-bundles.json').read_bytes());count=0
    for b in bundles:
        if a.seed is not None and b['seed']!=a.seed:continue
        if a.iterations is not None and b['iterations']!=a.iterations:continue
        parts=[]
        for r in b['parts']:
            data=(root/r['path']).read_bytes()
            if len(data)!=r['bytes']or hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError('compressed part mismatch')
            parts.append(data)
        compressed=b''.join(parts)
        if hashlib.sha256(compressed).hexdigest()!=b['compressed_sha256']:raise ValueError('archive checksum mismatch')
        expected={r['path']:r for r in b['members']};seen=set()
        with tarfile.open(fileobj=io.BytesIO(compressed),mode='r:gz')as archive:
            for member in archive:
                r=expected.get(member.name);output=(target/member.name).resolve()
                if not r or not member.isfile()or member.name in seen or member.size!=r['bytes']or not output.is_relative_to(target):raise ValueError('invalid model member')
                output.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256()
                with archive.extractfile(member)as source,output.open('xb')as dest:
                    while block:=source.read(1<<20):h.update(block);dest.write(block)
                if h.hexdigest()!=r['sha256']:raise ValueError('model checksum mismatch')
                seen.add(member.name);count+=1
        if seen!=set(expected):raise ValueError('incomplete model bundle')
    if not count:raise ValueError('no matching model bundle')
    print(json.dumps(dict(restored_files=count,models_training_started=False,destination=str(target))))


if __name__=='__main__':main()
