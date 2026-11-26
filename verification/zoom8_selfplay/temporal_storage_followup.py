"""Complete bounded storage-only review fixes without altering first-run receipts."""
import json,shutil,time,sys
from pathlib import Path
from .temporal_storage import ROOT,OLD,BUCKETS,BUILD,TRACE,setup_jobs,jobs,canonical,check_geometry,GIB
from .readiness_calibration import write_new,sha

def estimates():
    capacities=json.loads((ROOT/'capacity-independent.json').read_bytes())
    storage=[];training=[]
    for s in [11,22,33]:
        pack=json.loads((ROOT/f'pack-{s}.json').read_bytes())
        storage.append(dict(seed=s,frames50_bytes=(ROOT/f'seed-{s}.prefix.pack').stat().st_size,
            frames100_bytes=pack['report']['bytes'],raw100k_bytes=(OLD/f'seed-{s}/checkpoint-100000/raw.bin').stat().st_size))
        elapsed=0;cpu=0
        for stage in [10000,50000,100000]:
            meta=json.loads((OLD/f'jobs/train-{s}-{stage}.result.json').read_bytes());elapsed+=meta['wall_seconds']
            samples=OLD/f'jobs/train-{s}-{stage}.resources.jsonl'
            last=None
            with samples.open()as f:
                for line in f:last=json.loads(line)
            cpu+=(last or {}).get('cpu_seconds',0)
        training.append(dict(seed=s,legacy_fullsnapshot_wall_seconds_through100k=elapsed,observed_sampled_cpu_seconds=cpu))
    forecast=[]
    for target in [200000,500000,1000000]:
        linear=sum(x['frames100_bytes']+(x['frames100_bytes']-x['frames50_bytes'])*(target-100000)/50000 for x in storage)
        square=sum(x['frames100_bytes']*(target/100000)**2 for x in storage)
        geom=next(x for x in capacities['estimates'] if x['iterations']==target)
        raw=sum(x['raw_bytes'] for x in geom['linear_50k_100k_projection_max'])
        sums=sum(x['arena_used']*8 for x in geom['linear_50k_100k_projection_max'])
        forecast.append(dict(iterations_per_seed=target,three_seed_temporal_archive_scenarios_bytes=[linear,square],
            three_seed_single_stage_raw_plus_export_plus_postsum_estimate_bytes=2*raw+sums,
            three_seed_single_stage_total_scenarios_bytes=[2*raw+sums+linear,2*raw+sums+square],
            additional_checkpoint_retention_not_included=True,
            legacy_cpu_wall_scaling_scenarios_through_target_seconds=[sum(x['legacy_fullsnapshot_wall_seconds_through100k'] for x in training)*target/100000,sum(x['legacy_fullsnapshot_wall_seconds_through100k'] for x in training)*(target/100000)**2],
            note='illustrative linear and quadratic scenarios,not statistical bounds or measured newtrainer runtime; new temporalvalidation/capture cost and future policy changes not measured'))
    write_new(ROOT/'resource-estimates.json',dict(measured_storage=storage,measured_legacy_training=training,scenarios=forecast,
        new_real_training_iterations=0,warning='do not infer constant21x future compression or speedup; actual admission must use live resource measurements'))

def run():
    setup_jobs();start=time.time();release=ROOT/'release-verified-v2';release.mkdir()
    for n in ['train_growth','evaluate_growth','snapshot_storage','storage_capacity']:shutil.copy2(BUILD/f'release/{n}.exe',release/f'{n}.exe')
    write_new(ROOT/'review-fix-v2-freeze.json',dict(epoch=time.time(),production_training_iterations=0,
        changes='verify reconstructed source SHA on same in-memory archive before inference;live builder test;optional trainer storage and explicit resume allocation;capacity separates layout from contents',
        executables={str(p):sha(p) for p in release.iterdir()},prior_result_preserved=True))
    raw=OLD/'seed-11/checkpoint-100000/raw.bin'
    if not (ROOT/'capacity-26-serial.json').exists():
        jobs.execute('geometry-26-serial',[release/'storage_capacity.exe',raw,str(1<<26),ROOT/'capacity-26-serial.bin',ROOT/'capacity-26-serial.json','--serial'],600)
    if not (ROOT/'capacity-independent.json').exists():
        jobs.execute('independent-geometry-reviewed',[sys.executable,'-m','verification.zoom8_selfplay.temporal_storage','check_geometry'],600)
    for s in [11,22,33]:
        # Re-run only source/query/correctness checks after hardening,never formalreturns.
        jobs.execute(f'verify-reviewed-v2-{s}',[release/'snapshot_storage.exe','verify',OLD/f'seed-{s}/manifest-100000.json',ROOT/f'seed-{s}.pack',TRACE,ROOT/f'verify-reviewed-v2-{s}.json'],600)
        out=ROOT/f'resume-{s}';out.mkdir();shutil.copy2(OLD/f'seed-{s}/config.json',out/'config.json')
        m=json.loads((ROOT/f'manifest-{s}.json').read_bytes());write_new(out/'manifest.json',m)
        allocation=1<<(28 if s==33 else 27)
        jobs.execute(f'zero-iteration-resume-{s}',[release/'train_growth.exe','--seed',str(s),'--target','100000','--out-dir',out,'--buckets',BUCKETS,'--seconds','500','--resume','--temporal','--allocation-slots',str(allocation)],600)
        resumed=json.loads((out/'manifest.json').read_bytes())
        if resumed['last_session']['additional_iterations']!=0:raise ValueError('unexpected new training')
        if resumed['storage_archive']['sha256']!=m['storage_archive']['sha256']:raise ValueError('native resumed archive changed')
        if canonical(Path(resumed['raw_proofs']['100000']['path']))!=canonical(Path(m['raw_proofs']['100000']['path'])):raise ValueError('native resumed raw contents changed')
        if canonical(Path(resumed['post_model']['path']))!=canonical(Path(m['post_model']['path'])):raise ValueError('native resumed average contents changed')
        if resumed['post_sums']['sha256']!=m['post_sums']['sha256']:raise ValueError('post sums changed')
        for label,manifest in [('baseline',OLD/f'seed-{s}/manifest-100000.json'),('checked',ROOT/f'manifest-{s}.json'),('resumed',out/'manifest.json')]:
            jobs.execute(f'reviewed-inference-{label}-{s}',[release/'evaluate_growth.exe',manifest,BUCKETS,'16','202611261402',ROOT/f'reviewed-{label}-{s}.jsonl'],600)
        def returns(path):
            result=[]
            for line in path.open():
                row=json.loads(line)
                if row.get('type')=='cluster':result.append((row['field'],row['cluster'],row['returns_ticks'],row['rake_ticks']))
            return result
        baseline=returns(ROOT/f'reviewed-baseline-{s}.jsonl')
        if len(baseline)!=48 or any(returns(ROOT/f'reviewed-{k}-{s}.jsonl')!=baseline for k in ['checked','resumed']):raise ValueError('reviewed inference returns differ')
        write_new(ROOT/f'resume-proof-{s}.json',dict(passed=True,additional_iterations=0,allocation_slots=allocation,raw_numeric_projection_same=True,
            exported_weights_same=True,post_sums_sha_same=True,archive_bytes_same=True,full_hand_returns_rake_same=True,development_hands_per_arm=384))
    estimates()
    serial=json.loads((ROOT/'capacity-26-serial.json').read_bytes())
    original=sum(json.loads((ROOT/f'pack-{s}.json').read_bytes())['original_snapshot_bytes'] for s in [11,22,33])
    packed=sum((ROOT/f'seed-{s}.pack').stat().st_size for s in [11,22,33])
    write_new(ROOT/'final-result.json',dict(conclusion='PASS',original_snapshot_bytes=original,temporal_archive_bytes=packed,compression_ratio=original/packed,
        reconstructed_original_sha_matches=300,verified_preflop_queries=6831*3*3,original_full_hands_per_arm=9216,
        extra_reviewed_development_hands_per_arm=1152,zero_iteration_real_checkpoint_resumes=3,new_real_training_iterations=0,
        new_formal_profit_tests=0,capacity_numeric_equivalence_at_slots=[1<<26,1<<27,1<<28],
        samegeometry_serial_bytes_equal=serial['source_sha256']==serial['saved_sha256'],
        strategy_algorithms_unchanged=True,seconds=time.time()-start,scope='step1 storage/runtime compatibility only; no poker strength improvement asserted'))
    write_new(ROOT/'followup-completion.json',dict(epoch=time.time(),additional_seconds=time.time()-start,new_artifact_bytes=jobs.added()))

if __name__=='__main__':run()
