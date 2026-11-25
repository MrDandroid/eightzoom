"""Bounded corrected-average controller; preserves every old model and trainer.

Commands: build, test, matrix, pilot, judge, resume-check.
Default artifacts match the completed campaign. For an independent reproduction,
set ZOOM8_AVERAGE_ROOT and ZOOM8_AVERAGE_LOGS to new absolute directories first.
Existing jobs/artifacts are deliberately not overwritten. No paid service calls.
"""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from verification.zoom8_selfplay import jobs
from verification.zoom8_selfplay.headroom_resume import hidden_jobs
from verification.zoom8_selfplay.campaign import sha

ROOT=Path(os.environ.get('ZOOM8_AVERAGE_ROOT',str(jobs.ROOT/'average-correction-v1')))
LOGS=Path(os.environ.get('ZOOM8_AVERAGE_LOGS','experiments/generated/zoom8-average-v2/runtime'))
TARGET=Path('experiments/generated/zoom8-average-v2-target').resolve()
EXE=TARGET/'release/zoom8_average_v2.exe'
BUCKETS=Path('E:/eightzoom-real-v1-20261124/buckets-200')

def write_new(path,value):
    with path.open('x',encoding='utf8')as f:json.dump(value,f,indent=2);f.write('\n')

def spent():
    return 300+sum(json.loads(p.read_bytes())['wall_seconds']for p in LOGS.glob('*.result.json'))

def unique_data_bytes():
    seen=set();total=0
    for p in ROOT.rglob('*'):
        if not p.is_file():continue
        try:s=p.stat()
        except FileNotFoundError:continue
        key=(s.st_dev,s.st_ino)
        if key not in seen:total+=s.st_size;seen.add(key)
    return total

def data_guard():
    return 'new_candidate_data_above28GB'if unique_data_bytes()>28_000_000_000 else None

def run(name,command,seconds,env=None):
    if (LOGS/(name+'.result.json')).exists():raise FileExistsError(name)
    remaining=7200-spent()
    if remaining<=30:raise RuntimeError('120minute accumulated compute cap')
    process=None
    def own(proc):
        nonlocal process
        process=proc
    jobs.LOGS=LOGS
    with hidden_jobs(on_spawn=own):
        try:r=jobs.job(name,command,min(seconds,remaining),env,resource_guard=data_guard)
        except BaseException:
            if process is not None and process.poll()is None:
                jobs.ProcessTree(process).stop();process.wait(timeout=5)
            raise
    if r['exit_code']!=0 or r['stop_reason']:raise RuntimeError(f'guarded job stopped: {name}')
    return r

def benchmark(seed,mode,warm,nodes,seconds,label):
    name=f'{label}-warm{warm}-seed{seed}-{mode}'
    command=[EXE,'benchmark-root','--seed',str(seed),'--mode',mode,'--max-nodes',str(nodes),'--seconds',str(seconds)]
    if warm:command+=['--warmup-iterations',str(warm),'--buckets',BUCKETS]
    if warm==1000 and seed==11 and mode=='full':
        command+=['--output-overlay',ROOT/f'{label}-warm1000-seed11-corrected-preflop.json']
    r=run(name,command,8*seconds+75,{'RAYON_NUM_THREADS':'1'})
    data=json.loads((LOGS/(name+'.stdout.log')).read_bytes())
    write_new(ROOT/(name+'.json'),dict(job=r,data=data))
    return data

def audit_worker():
    """Independent bounded-memory hashes/record shapes; no strategy EV oracle."""
    import numpy as np
    from verification.zoom8_selfplay.score import read_state,read_snapshots
    frozen=json.loads((ROOT/'pilot-freeze.json').read_bytes())
    assert sha(EXE)==frozen['binary_sha256']
    for name,h in frozen['source_sha256'].items():assert sha(Path(name))==h,name
    bucket_hash={name:sha(BUCKETS/name)for name in ('meta.txt','flop.u16','turn.u16','river.u16')}
    checked=[]
    for seed in (11,22,33):
        run=ROOT/'pilot'/f'seed-{seed}'
        config=json.loads((run/'config.json').read_bytes())
        assert config['seed']==seed and config['bucket_sha256']==bucket_hash
        assert config['game']==dict(players=8,stacks=[40000]*8,sb=100,bb=200,rake_bps=500,cap_bb=5,rake_preflop=False)
        assert config['average_every']==1000 and config['snapshot_every']==10000 and config['threads']==1
        events=[json.loads(line)for line in (LOGS/f'pilot-seed{seed}.stderr.log').read_bytes().splitlines()]
        averages=[x for x in events if x.get('event')=='pilot-average']
        assert [x['iteration']for x in averages]==list(range(1000,50001,1000))
        assert all(x['committed'] and len(x['passes'])==8 and all(p['status']=='complete'for p in x['passes'])for x in averages)
        for t in (10000,50000):
            cp=run/f'checkpoint-{t}';m=json.loads((cp/'complete.json').read_bytes())
            assert m['format']=='zoom8-corrected-pilot-checkpoint-v1' and m['boundary']==t
            assert m['config_sha256']==sha(run/'config.json') and m['bucket_sha256']==bucket_hash
            event=next(x for x in averages if x['iteration']==t)
            assert m['source_fingerprint']==event['snapshot'] and m['corrected_rows']==event['corrected_rows']
            for name,h in m['files'].items():assert sha(cp/name)==h,(seed,t,name)
            meta=json.loads((cp/'average.bin.meta.json').read_bytes())
            assert meta['format']=='zoom8-hybrid-corrected-preflop-pure-snapshot-postflop-inference-v2' and meta['inference_only']
            assert meta['iteration']==t and meta['config_sha256']==m['config_sha256']
            assert meta['model_sha256']==m['files']['average.bin'] and meta['checkpoint_sha256']==m['files']['raw.bin']
            assert meta['overlay_sha256']==m['files']['corrected.json'] and meta['snapshot_sha256']==m['files']['snapshots.sum']
            assert meta['source_preflop_fingerprint']==m['source_fingerprint'] and meta['corrected_preflop_rows']==m['corrected_rows']
            assert meta['bucket_sha256']==bucket_hash and meta['snapshot_count']==m['snapshot_count']==t//10000
            assert os.path.samefile(cp/'average.bin',run/f'average-{t}.bin')
            assert os.path.samefile(cp/'average.bin.meta.json',run/f'average-{t}.bin.meta.json')
            raw,a=read_state(cp/'raw.bin');raw_rows=len(raw);raw_slots=len(a);del raw,a
            coverage,a=read_snapshots(cp/'snapshots.sum');assert len(coverage)==t//10000;del a
            inf,a=read_state(cp/'average.bin');inference_rows=len(inf);inference_slots=len(a)
            for i in range(0,len(a),1000000):assert np.all(a[i:i+1000000]>=0),'negative inference weights'
            del inf,a
            checked.append(dict(seed=seed,iteration=t,corrected_rows=m['corrected_rows'],raw_rows=raw_rows,raw_slots=raw_slots,
                inference_rows=inference_rows,inference_slots=inference_slots,snapshot_count=len(coverage),files=m['files'],
                config_sha256=m['config_sha256'],all_hashes_and_shapes_match=True))
    result=dict(format='zoom8-corrected-pilot-independent-artifact-audit-v1',checkpoints=checked,
        completed_cycles=150,completed_seat_passes=1200,additional_training_iterations=0,
        unique_phase_bytes=unique_data_bytes(),source_and_bucket_hashes_match=True,
        scope='All six bundle hashes/configs/native record shapes/nonnegative inference weights/sidecar links checked. Multi-GB overlay JSON is hash-checked here; witnessed semantic load is separately exercised by native seed11 zero-iteration resume. No action-value or strength claim.')
    write_new(ROOT/'pilot-bundle-audit.json',result)
    print(json.dumps(result))

def verify_archive(dest):
    from verification.zoom8_selfplay.publish import unpack_digest
    manifest=json.loads((dest/'archive.json').read_bytes())
    for name,entry in manifest['files'].items():
        assert sha(dest/name)==entry['sha256'] and (dest/name).stat().st_size==entry['bytes'],name
    for entry in manifest['compressed_streams']:
        assert unpack_digest([dest/p for p in entry['parts']])==(entry['source_sha256'],entry['source_bytes'])
    print(json.dumps(dict(archive=str(dest),files=len(manifest['files']),streams=len(manifest['compressed_streams']),verified=True)))

def main():
    ROOT.mkdir(exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True)
    command=sys.argv[1]
    env={'CARGO_TARGET_DIR':str(TARGET),'CARGO_BUILD_JOBS':'2','RAYON_NUM_THREADS':'1'}
    cargo=shutil.which('cargo')
    tag=hashlib.sha256(''.join(sha(p)for p in sorted(Path('learning/zoom8_average_v2/src').glob('*.rs'))).encode()).hexdigest()[:10]
    if command=='build':
        if EXE.exists():
            archive=ROOT/'binaries';archive.mkdir(exist_ok=True)
            dest=archive/f'zoom8_average_v2-{sha(EXE)}.exe'
            if not dest.exists():shutil.copyfile(EXE,dest)
            assert sha(dest)==sha(EXE)
        run('root-release-check-'+tag,[cargo,'build','--release','--locked','--offline','--manifest-path','learning/zoom8_average_v2/Cargo.toml'],300,env)
    elif command=='test':run('root-tests-'+tag,[cargo,'test','--locked','--offline','--manifest-path','learning/zoom8_average_v2/Cargo.toml','--','--nocapture'],180,env)
    elif command=='matrix':
        freeze=dict(format='zoom8-full-average-resource-freeze-v1',created_epoch=time.time(),
            binary_sha256=sha(EXE),source_sha256={str(p):sha(p)for p in sorted(Path('learning/zoom8_average_v2').rglob('*'))if p.is_file()},
            seeds=[11,22,33],warmups=[0,1000],modes=['full','legacy-support'],
            first_limits=dict(max_nodes=5000000,seconds=20),
            escalation='Only full seed11 for each warmup if initial pass censored but job/resource guard succeeded; max20Mnodes/60sec per seat. Preserve initial results.',
            training='1000iteration resource warmup only, not candidate campaign/strength evaluation; no old checkpoint loaded.',
            diagnostic_artifact='Only full seed11 warm1000 writes a preflop-only overlay if all8passes complete; create-new and immediate reload verification. Full-game model/playing strength not established.',
            total_process_wall_cap_seconds=7200,reserved_development_seconds=300,
            ram_floor=4*1024**3,E_free_floor=500*1024**3,api_dollars=0,server_dollars=0)
        write_new(ROOT/'resource-freeze.json',freeze)
        for warm in(0,1000):
            for seed in(11,22,33):
                for mode in('legacy-support','full'):
                    benchmark(seed,mode,warm,5000000,20,'initial')
        for warm in(0,1000):
            initial=json.loads((ROOT/f'initial-warm{warm}-seed11-full.json').read_bytes())['data']['report']
            if not initial['committed']:
                benchmark(11,'full',warm,20000000,60,'escalated')
        write_new(ROOT/'matrix-completed.json',dict(process_wall_seconds_plus_development_reservation=spent(),models_changed=False,campaign_training=False))
    elif command=='pilot':
        pilot=ROOT/'pilot';pilot.mkdir(exist_ok=True)
        write_new(ROOT/'pilot-freeze.json',dict(format='zoom8-corrected-early-pilot-freeze-v1',created_epoch=time.time(),
            binary_sha256=sha(EXE),source_sha256={str(p):sha(p)for p in sorted(Path('learning/zoom8_average_v2').rglob('*'))if p.is_file()},
            seeds=[11,22,33],target=50000,checkpoints=[10000,50000],corrected_boundaries='Every1000 completediterations; newexplicitprofile, notcausalcomparison to old v3 interval10 average.',
            node_limit_per_pass=20000000,seconds_per_pass=60,total_process_wall_cap=7200,max_new_unique_file_bytes=28000000000,
            per_seed_internal_seconds=900,quality=dict(development_only=True,clusters_per_field=512,deck_seed=6070611,
                fields=3,hero_rotations=8,teacher_used=False,final_deck9080199_used=False,
                purpose='Early checkpoint learning curve, not mature-strength PASS/FAIL or clean attribution against oldavg schedules.'),
            no_automatic_beyond50000=True,no_paid_services=True))
        for seed in(11,22,33):
            run(f'pilot-seed{seed}',[EXE,'pilot','--seed',str(seed),'--buckets',BUCKETS,
                '--out-dir',pilot/f'seed-{seed}','--target','50000','--seconds','900'],975,{'RAYON_NUM_THREADS':'1'})
            assert(pilot/f'seed-{seed}/checkpoint-50000/complete.json').exists(),'Target checkpoint missing; no silent retry'
        write_new(ROOT/'pilot-completed.json',dict(process_wall_with_reservation=spent(),unique_bytes=unique_data_bytes(),target=50000,seeds=[11,22,33]))
    elif command=='judge':
        from verification.zoom8_selfplay import resource_continue as old
        pilot=ROOT/'pilot';native=ROOT/'pilot-development-native.jsonl'
        frozen=json.loads((ROOT/'pilot-freeze.json').read_bytes())
        assert sha(EXE)==frozen['binary_sha256']
        models=[pilot/f'seed-{s}/average-{t}.bin'for t in(10000,50000)for s in(11,22,33)]
        assert all(p.is_file()for p in models)
        run('pilot-native-judge',[old.EXE.parent/'evaluate.exe',pilot/'seed-11/config.json',BUCKETS,'512','6070611',native,*models],600,{'RAYON_NUM_THREADS':'1','ZOOM8_UNKNOWN_POLICY':'uniform'})
        run('pilot-native-score',[sys.executable,'-m','verification.zoom8_selfplay.score',native,ROOT/'pilot-development-results.json','--summary-only'],180)
    elif command=='verify-archive':verify_archive(Path(sys.argv[2])if len(sys.argv)>2 else Path('experiments/zoom8-average-correction-v1'))
    elif command=='audit':run('pilot-bundle-audit',[sys.executable,'-m','verification.zoom8_selfplay.average_correction','audit-worker'],300)
    elif command=='audit-worker':audit_worker()
    elif command=='resume-check':
        # A zero-additional-iteration production checkpoint load. The native
        # loader verifies all witnessed rows; no training/averaging is requested.
        frozen=json.loads((ROOT/'pilot-freeze.json').read_bytes())
        assert sha(EXE)==frozen['binary_sha256']
        run('pilot-resume-check-seed11',[EXE,'pilot','--seed','11','--buckets',BUCKETS,
            '--out-dir',ROOT/'pilot/seed-11','--target','50000','--seconds','900','--resume'],975,
            {'RAYON_NUM_THREADS':'1'})
        report=json.loads((LOGS/'pilot-resume-check-seed11.stdout.log').read_bytes())
        assert report['status']=='completed' and report['resume_from']==50000
        assert report['native_iterations_executed']==50000
        write_new(ROOT/'pilot-resume-check.json',dict(report=report,additional_training_iterations=0))
    else:raise ValueError(command)

if __name__=='__main__':main()
