"""Publish bounded real-data evidence, with independent ledger and bucket checks. No HTTP."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
from datetime import datetime, timezone

from .network import ROOT, DATA, WORK, REV, save

OUT = WORK/'experiments/sharingan-real-v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = rows(ROOT/'download-ledger.jsonl')
    sizes = [26843545600]*6+[8844898888]
    for r in ledger:
        assert REV in r['url']
        if r['error'] is not None:
            assert r['body_bytes']==0 and r['status'] is None, r
            continue
        if r['offset'] is not None:
            headers={k.lower():v for k,v in r['headers'].items()}
            a,b,n=map(int,re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', headers['content-range']).groups())
            part=int(re.search(r'part-(\d\d)',r['url']).group(1))
            assert r['status']==206 and a==r['offset'] and b==a+r['length']-1
            assert n==sizes[part] and r['body_bytes']==r['length']
    total = sum(r['body_bytes'] for r in ledger)
    assert total == 313237332
    save(ROOT/'download-final-audit.json',dict(body_bytes=total,
        zero_payload_timeout_attempts=sum(r['error'] is not None for r in ledger),
        required_pages_recovered=True,
        revision_pinned=True, exact_206_offsets_lengths_and_part_totals=True,
        full_model_sha256_verified=False, measurement='HTTP response payload only; transport overhead not measured'))
    bucket_checks=[]
    for mode in ('query','drive'):
        for r in rows(ROOT/f'{mode}-bucket-audit.jsonl'):
            if r['event']!='bucket_audit' or r['table'] is None:
                continue
            with (DATA/'buckets-200'/r['table']).open('rb') as f:
                f.seek(r['byte_offset']); raw=f.read(2)
            assert int.from_bytes(raw,'little')==r['native_bucket']==r['recorded_native_bucket']
            bucket_checks.append(dict(mode=mode,id=r['id'],table=r['table'],index=r['index'],
                byte_offset=r['byte_offset'],raw_hex=raw.hex(),bucket=r['native_bucket']))
    assert len(bucket_checks)==811
    save(ROOT/'all-postflop-bucket-byte-audit.json',dict(verified_postflop_records=len(bucket_checks),
        native_canonical_indices=True, independent_u16_decode=True,
        limit='Canonical suit-isomorphism indexing remains the unchanged upstream implementation.', checks=bucket_checks))
    found=[]
    for mode in ('query','drive'):
        found.extend(r for r in rows(ROOT/f'{mode}-native.jsonl') if r.get('event')=='result' and r['status']=='found')
    assert len(found)==1996
    unique=len({r['key'] for r in found})
    assert unique==1716
    exe=ROOT/'target/release/sharingan-real-native.exe'
    assert sha(exe)=='9b49461496932f68d17b4f87f89d7384813c3c50af0426c919a70efeab967eb3'
    shutil.copyfile(exe,OUT/exe.name)
    for name in ('real-layout.json','actual-examples.json','bucket-files.json','drive-latencies.json',
                 'query-result.json','drive-result.json','offline-query-result.json','offline-drive-result.json',
                 'download-final-audit.json','native-memory-etw-summary.json','session.json'):
        shutil.copyfile(ROOT/name,OUT/name)
    from verification.sharingan_large.guard import tree_sizes
    allocated=tree_sizes(ROOT,DATA)
    save(OUT/'result.json',dict(conclusion='PASS', level='Real six-player pure-Blueprint inference and integration smoke only',
        source_commit='6a11d9b4e44e4819ed5eacb53552118ed1374f1b',model_revision=REV,
        model_file_bytes=169906172488, full_model_downloaded=False, download_body_bytes=total,
        real_found_queries=1996, unique_found_keys=unique, hands_completed=200,
        drive_queries=1913, drive_missing=0, passive_probe_found=83, passive_probe_missing=109,
        illegal_actions=0, settlement_errors=0, fallback_actions=0,
        all_postflop_bucket_records_independently_byte_checked=811,
        full_bucket_tar_sha256='72c46597e63c6a245037d65989e72e8d03e76078aa758f149a9b2c61694227bc',
        actual_allocation_snapshot=allocated, executable_sha256=sha(exe),
        profit_reproduction=False, eight_player_migration=False,
        publication_utc=datetime.now(timezone.utc).isoformat()))
    with (OUT/'street-results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['street','drive_found','passive_found','passive_missing','native_lookup_p50_us','p95_us','p99_us','max_us'])
        timings=json.loads((ROOT/'drive-latencies.json').read_text())['per_street_native_lookup']
        for i,(name,n,p,m) in enumerate(zip(['preflop','flop','turn','river'],[1246,320,216,131],[48,35,0,0],[0,13,48,48])):
            t=timings[str(i)];w.writerow([name,n,p,m,t['p50_us'],t['p95_us'],t['p99_us'],t['max_us']])
    # Preserve original raw bytes and actual fragments in one archive, not thousands of loose Git files.
    paths=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.log','.bin','.models','.parts','.md')]
    paths+=list((ROOT/'real-pages').glob('*.bin'))
    manifest=[]
    for p in sorted(paths):
        manifest.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    save(OUT/'evidence-manifest.json',manifest)
    with (OUT/'evidence.tar.gz').open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as zipped:
            with tarfile.open(fileobj=zipped,mode='w|') as tar:
                for p in sorted(paths):tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
    source=Path('C:/Users/Administrator/.codex/cache/eightzoom-research/poker-sharingan-main')
    shutil.copyfile(source/'LICENSE',OUT/'UPSTREAM-LICENSE')
    save(OUT/'SHA256.json',[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p))
        for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='SHA256.json'])
    print(json.dumps(dict(output=str(OUT),body_bytes=total,bucket_checks=len(bucket_checks),
                          archive_bytes=(OUT/'evidence.tar.gz').stat().st_size,unique_keys=unique)))


if __name__=='__main__':main()
