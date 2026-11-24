"""Restore and hash-check saved genuine fragments, offline, into a new directory."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--destination',required=True)
    p.add_argument('--artifacts',default='experiments/sharingan-real-v1')
    args=p.parse_args()
    source=Path(args.artifacts)
    expected={r['path']:r for r in json.loads((source/'evidence-manifest.json').read_bytes())}
    assert sum(r['bytes'] for r in expected.values())<500_000_000
    destination=Path(args.destination).resolve()
    destination.mkdir(parents=True,exist_ok=False)
    seen=set()
    with tarfile.open(source/'evidence.tar.gz','r:gz') as tar:
        for member in tar:
            name=member.name
            row=expected.get(name)
            if row is None or name in seen or not member.isfile() or member.size!=row['bytes']:
                raise ValueError('unexpected archive member: '+name)
            target=(destination/name).resolve()
            if not target.is_relative_to(destination):raise ValueError('archive path escape')
            data=tar.extractfile(member).read()
            if hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('artifact hash mismatch: '+name)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data);seen.add(name)
    if seen!=set(expected):raise ValueError('missing archive members')
    print(json.dumps(dict(success=True,verified_files=len(seen),destination=str(destination),network_bytes=0)))


if __name__=='__main__':main()
