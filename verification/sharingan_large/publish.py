"""Lossless publication after temporary-file cleanup; no experiments are rerun."""
import csv
import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
from .analyze import BASE,ROOT,read,save

DEST=Path('experiments/sharingan-large-v2')
def main():
    if DEST.exists():raise RuntimeError('Do not overwrite a delivered experiment')
    if not read(ROOT/'cleanup.json')['complete']:raise RuntimeError('clean temporary files first')
    jobs=[]
    for root in [BASE,ROOT]:
        jobs += [j for j in (json.loads(line) for line in (root/'ledger.jsonl').read_text(encoding='utf-8').splitlines()) if j['event']=='end']
    result=read(BASE/'result.json');result['resources'].update(jobs=len(jobs),
        measured_guarded_wall_seconds=sum(j['elapsed_seconds'] for j in jobs),child_cpu_seconds=sum(j['child_cpu_seconds'] for j in jobs))
    result['resources']['cutoff_utc']=max(j['end_utc'] for j in jobs)
    now=dt.datetime.now(dt.timezone.utc);session=read(BASE/'session.json')
    result['delivery_prepared_utc']=now.isoformat()
    result['elapsed_calendar_seconds_to_publication']=(now-dt.datetime.fromisoformat(session['started_utc'])).total_seconds()
    assert result['elapsed_calendar_seconds_to_publication']<7200
    result['executable']={'path':str(BASE/'target/release/sharingan-runtime-pilot.exe'),
        'sha256':hashlib.sha256((BASE/'target/release/sharingan-runtime-pilot.exe').read_bytes()).hexdigest()}
    save(BASE/'result.json',result)
    DEST.mkdir(parents=True);(DEST/'raw').mkdir()
    save(DEST/'result.json',result)
    rows=[]
    for s in result['pilot_stages']:
        for label in ['query_end_to_end','compact','positioned']:
            h=s[label];rows.append({'stage':s['stage'],'measurement':label,'operations':h['operations'],
              **{f'p{p}_ns_upper_bound':h[f'p{p}_ns_upper_bound'] for p in [50,95,99]},'max_ns_exact':h['max_ns_exact'],
              'actual_entry_bytes_consumed':h['actual_entry_bytes_consumed'],'operations_per_wall_second':h['operations_per_wall_second']})
    with (DEST/'measurements.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    entries=[]
    for path in sorted(BASE.rglob('*')):
        if not path.is_file() or path.relative_to(BASE).parts[0]=='target' or path.suffix=='.lock':continue
        rel=path.relative_to(BASE).as_posix();data=path.read_bytes();out=DEST/'raw'/(rel.replace('/','__')+'.gz')
        with out.open('xb') as f:
            with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:z.write(data)
        entries.append({'source_relative':rel,'source_bytes':len(data),'source_sha256':hashlib.sha256(data).hexdigest(),
          'published':str(out),'gzip_sha256':hashlib.sha256(out.read_bytes()).hexdigest()})
    save(DEST/'artifact-manifest.json',{'format':'large-pilot-lossless-artifacts-v2','raw_entries':entries,
       'temporary_sparse_and_dense_deleted':True,'compiled_program_local':result['executable'],'all_original_attempt_records_included':True})
    print(json.dumps({'published_artifacts':len(entries),'jobs':len(jobs),'elapsed_calendar_minutes':result['elapsed_calendar_seconds_to_publication']/60,'verdict':result['verdict']}))
if __name__=='__main__':main()
