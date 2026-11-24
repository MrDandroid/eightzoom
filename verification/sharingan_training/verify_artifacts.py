"""Offline checks of delivered models/raw evidence; no strategy execution."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT=Path('experiments/sharingan-training-v1')


def main():
    verified=0
    for b in json.loads((ROOT/'model-bundles.json').read_bytes()):
        pieces=[]
        for r in b['parts']:
            d=(ROOT/r['path']).read_bytes();assert len(d)==r['bytes']and hashlib.sha256(d).hexdigest()==r['sha256'];pieces.append(d)
        compressed=b''.join(pieces);assert hashlib.sha256(compressed).hexdigest()==b['compressed_sha256']
        expected={r['path']:r for r in b['members']};seen=set()
        with tarfile.open(fileobj=io.BytesIO(compressed),mode='r:gz')as tar:
            for m in tar:
                assert m.isfile()and m.name in expected and m.name not in seen
                r=expected[m.name];assert m.size==r['bytes'];h=hashlib.sha256()
                with tar.extractfile(m)as f:
                    while block:=f.read(1<<20):h.update(block)
                assert h.hexdigest()==r['sha256'];seen.add(m.name);verified+=1
        assert seen==set(expected)
    expected={r['path']:r for r in json.loads((ROOT/'metadata-manifest.json').read_bytes())};seen=set()
    with tarfile.open(ROOT/'metadata.tar.gz','r:gz')as tar:
        for m in tar:
            assert m.isfile()and m.name in expected and m.name not in seen
            h=hashlib.sha256(tar.extractfile(m).read()).hexdigest();assert h==expected[m.name]['sha256'];seen.add(m.name)
    assert seen==set(expected)
    h=hashlib.sha256()
    with gzip.open(ROOT/'final-hands.jsonl.gz','rb')as f:
        while block:=f.read(1<<20):h.update(block)
    assert h.hexdigest()==json.loads((ROOT/'evaluation-replay-check.json').read_bytes())['sha256']
    print(json.dumps(dict(success=True,verified_model_members=verified,verified_metadata_members=len(seen),raw_evaluation_sha256=h.hexdigest(),training_started=False)))


if __name__=='__main__':main()
