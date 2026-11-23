"""Keep every raw evaluation byte while avoiding large uncompressed Git blobs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def digest(value):return hashlib.sha256(value).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--directory",type=Path,default=Path(__file__).parent)
    args=parser.parse_args();rows=[]
    for path in sorted(args.directory.glob("*.json")):
        if path.stat().st_size<1_000_000:continue
        raw=path.read_bytes();value=json.loads(raw)
        if value.get("format")!="zoom8-neural-independent-evaluation-v1":continue
        target=Path(str(path)+".gz")
        if target.exists():
            stored=target.read_bytes()
            if gzip.decompress(stored)!=raw:raise ValueError(f"conflicting existing archive: {target}")
        else:
            stored=gzip.compress(raw,compresslevel=6,mtime=0)
            with target.open("xb") as stream:stream.write(stored)
            if gzip.decompress(target.read_bytes())!=raw:raise ValueError("archive roundtrip changed data")
        rows.append({"original_path":path.as_posix(),"original_bytes":len(raw),"original_sha256":digest(raw),
                     "archive_path":target.as_posix(),"archive_bytes":len(stored),"archive_sha256":digest(stored),"roundtrip_exact":True})
    manifest={"format":"neural-multiway-exact-raw-evaluation-archives-v1","archives":rows,
              "scope":"Complete original JSON, including every terminal outcome, is compressed without editing. Originals remain local; .json.gz copies are tracked in Git. Read helpers accept either form."}
    (args.directory/"raw-evaluation-manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"reports":len(rows),"original_bytes":sum(r['original_bytes'] for r in rows),"archive_bytes":sum(r['archive_bytes'] for r in rows)}))


if __name__=="__main__":main()
