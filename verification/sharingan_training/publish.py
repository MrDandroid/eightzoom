"""Publish actual models and raw evidence, never trains or changes a strategy."""
from datetime import datetime,timezone
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time
from .job import ROOT,save
from .train import sha

OUT=Path('experiments/sharingan-training-v1')
STAGES=(16,400,4496,8592,12688,16784,20000)


def archive(destination,paths,base):
    with Path(destination).open('wb')as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=1)as zipped:
            with tarfile.open(fileobj=zipped,mode='w|')as tar:
                for p in paths:tar.add(p,arcname=p.relative_to(base).as_posix(),recursive=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'models').mkdir(exist_ok=True);(OUT/'bin').mkdir(exist_ok=True)
    inventory=[];curve=[];bundles=[]
    for seed in (11,22,33):
        nodes=0
        for t in STAGES:
            d=ROOT/f'seed-{seed}'/f'it-{t}';m=json.loads((d/'manifest.json').read_bytes());nodes+=m['stage_nodes'];m['cumulative_nonterminal_nodes']=nodes
            files=[]
            for name in ('blueprint.bin','snapshots.sum','config.txt','progress.txt','final.bin','policy.plcp'):
                p=d/name
                if p.is_file():files.append(dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p)))
            m['actual_files']=files;inventory.append(m)
            curve.append([seed,t,t*6,nodes,m['infosets'],m['slots'],m['stage_wall_seconds']])
            if t in (16,400,4496,20000):
                wanted=[d/name for name in ('blueprint.bin','snapshots.sum','config.txt','progress.txt','manifest.json','policy.plcp')if (d/name).exists()]
                output=OUT/'models'/f'seed-{seed}-it-{t}.tar.gz';archive(output,wanted,ROOT)
                compressed_sha=sha(output);parts=[]
                if output.stat().st_size>16_000_000:
                    with output.open('rb')as r:
                        part=0
                        while b:=r.read(16_000_000):
                            piece=output.with_name(output.name+f'.part{part:03d}');piece.write_bytes(b);parts.append(piece);part+=1
                    assert output.resolve().is_relative_to((OUT/'models').resolve())
                    # Windows readers may briefly retain a newly written archive handle.
                    for attempt in range(30):
                        try:output.unlink();break
                        except PermissionError:
                            if attempt==29:raise
                            time.sleep(.1)
                else:parts=[output]
                bundles.append(dict(seed=seed,iterations=t,compressed_sha256=compressed_sha,
                    parts=[dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=sha(p))for p in parts],
                    members=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p))for p in wanted]))
        print(f'packed seed {seed}',flush=True)
    save(OUT/'models.json',inventory)
    save(OUT/'model-bundles.json',bundles)
    with (OUT/'training-curve.csv').open('w',newline='')as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['seed','iterations','CFR_traversals','nonterminal_nodes','infosets','slots','stage_process_wall_seconds']);w.writerows(curve)
    for name in ('pluribus.exe','sharingan-train-native.exe','independent_eval.exe','state_audit.exe'):
        shutil.copyfile(ROOT/'target/release'/name,OUT/'bin'/name)
    for name in ('independent-export-audit.json','training-freeze.json','evaluation-development-freeze.json','evaluation-final-freeze.json','source-preparation.json','exact-resume.stdout.log','real-own-strategy-examples.json','evaluation-replay-check.json','server-price-source.json','hetzner-official-prices.json'):
        shutil.copyfile(ROOT/name,OUT/name)
    # Raw hand data, compressed byte-for-byte; replay is identical and need not be duplicated.
    for name in ('final-hands.jsonl','development-hands.jsonl'):
        with (ROOT/name).open('rb')as source,(OUT/(name+'.gz')).open('wb')as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=1)as zipped:shutil.copyfileobj(source,zipped,1<<20)
    metadata=[p for p in ROOT.iterdir()if p.is_file()and(p.suffix in('.json','.log')or p.name.endswith('.resource.jsonl'))]
    metadata+=[p for p in ROOT.glob('seed-*/it-*/manifest.json')]
    save(OUT/'metadata-manifest.json',[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p))for p in sorted(metadata)])
    archive(OUT/'metadata.tar.gz',sorted(metadata),ROOT)
    results=[json.loads(p.read_bytes())for p in ROOT.glob('*.result.json')]
    resources=dict(jobs=len(results),all_completed_jobs_successful=all(x['exit_code']==0 for x in results),
        maximum_sampled_working_set_bytes=max(x['peak_working_set_bytes']for x in results),
        sampled_cpu_seconds_lower_bound=sum(x['cpu_seconds_last_sample']for x in results),
        process_wall_seconds_sum=sum(x['wall_seconds']for x in results),
        scopes='CPU and RSS sampled every0.25s, may miss subsecond peaks. Not total development CPU or physical disk IO.',
        supervisor_race='One seed33 process exited during psutil sampling; uncommitted working state was discarded and iteration8592 bundle restored.',
        retained_training_iterations=60000,retained_CFR_traversals=360000,discarded_attempt_iterations=4096,
        original_CLI_pilot_iterations=16,exact_resume_diagnostic_iterations=20004,
        paid_api_usd=0,server_cost=0,gpu_training=False,full_public_weights_downloaded=False)
    save(OUT/'resources.json',resources)
    shutil.copyfile('C:/Users/Administrator/.codex/cache/eightzoom-research/poker-sharingan-main/LICENSE',OUT/'UPSTREAM-LICENSE')
    print(json.dumps(dict(models=len(inventory),files=sum(1 for p in OUT.rglob('*')if p.is_file()),
        publication_bytes=sum(p.stat().st_size for p in OUT.rglob('*')if p.is_file()),published_utc=datetime.now(timezone.utc).isoformat())))


if __name__=='__main__':main()
