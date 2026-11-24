"""One frozen native-only coverage attribution. Never trains or changes a model."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
from . import jobs
from .campaign import sha

BASE=jobs.ROOT
ROOT=BASE/'unknown-policy-attribution-v1'
LOGS=Path('experiments/generated/zoom8-unknown-policy-v1')
EXE=jobs.EXE.parent/'evaluate.exe'
DENSITY=BASE/'averaging-density-v1'
CLUSTERS=8192
SEED=6060757
TRACE_CLUSTERS=8
TIME_CAP=900
DATA_GUARD=1_400_000_000
DATA_CAP=1_500_000_000
OUTSIDE_RESERVE=500_000_000


def bytes_in(path):
    total=0
    for p in path.rglob('*')if path.exists()else ():
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass # Cargo may rename/remove its own temporary objects.
    return total


def guard():
    baseline=json.loads((ROOT/'outside-disk-baseline.json').read_bytes())
    growth=sum(max(0,bytes_in(Path(p))-n)for p,n in baseline.items())
    if growth>OUTSIDE_RESERVE:return 'attribution_peripheral_growth_guard'
    return 'attribution_result_growth_guard'if bytes_in(ROOT)>DATA_GUARD else None


def execute(name,command,seconds=240,environment=None):
    spent=sum(json.loads(p.read_bytes())['wall_seconds']for p in LOGS.glob('*.result.json'))
    remaining=TIME_CAP-spent
    if remaining<5 or bytes_in(ROOT)>DATA_CAP:raise RuntimeError('Frozen attribution budget reached')
    path=LOGS/(name+'.result.json')
    if path.exists():
        result=json.loads(path.read_bytes());assert result['command']==list(map(str,command))
    else:result=jobs.job(name,command,min(seconds,remaining),environment,resource_guard=guard)
    assert result['exit_code']==0 and not result['stop_reason'],'Inspect retained attribution output before retry'
    assert bytes_in(ROOT)<=DATA_CAP
    return result


def identity(arm):return arm.replace('\\','/').lower()


def prefix_overlap(new,old,models,limit):
    wanted={identity(str(p))for p in models}|{'uniform','fold_free_check'}
    observed={};old_found={}
    keys=('returns_ticks','rake_ticks','hero_decisions_by_street','matched_by_street',
          'missing_by_street','shape_mismatch_by_street','empty_export_weights_by_street')
    protocols=[]
    for path,target in ((new,observed),(old,old_found)):
        with path.open(encoding='utf-8')as f:
            for line in f:
                row=json.loads(line)
                if row['type']=='protocol':protocols.append(row)
                if row['type']!='cluster'or row['cluster']>=limit or identity(row['arm'])not in wanted:continue
                key=(identity(row['arm']),row['field'],row['cluster'])
                assert key not in target
                target[key]={k:row[k]for k in keys}
    assert protocols[0]['deck_seed']==protocols[1]['deck_seed']
    for key in ('game','sizing'):assert protocols[0]['configuration'][key]==protocols[1]['configuration'][key]
    hashes=[{identity(k):v for k,v in p['model_sha256'].items()}for p in protocols]
    for model in models:assert hashes[0][identity(str(model))]==hashes[1][identity(str(model))]
    assert len(observed)==len(old_found)==limit*3*len(wanted)
    assert observed==old_found,'New default/trace path differs from the frozen earlier native outcomes'
    return dict(verified=True,cluster_prefix=limit,matched_arm_field_cluster_rows=len(observed),
        matched_hand_outcomes=len(observed)*8,integer_outcomes_rakes_and_diagnostics_equal=True,
        same_model_sha256={str(p):hashes[0][identity(str(p))]for p in models},
        new_sha256=sha(new),old_sha256=sha(old))


def main():
    ROOT.mkdir(parents=True,exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True);jobs.LOGS=LOGS
    baseline=ROOT/'outside-disk-baseline.json'
    if not baseline.exists():
        jobs.save(baseline,{str(p):bytes_in(p)for p in (LOGS,BASE/'binaries',EXE.parent.parent)})
    models=[DENSITY/'dense'/f'seed-{s}'/'average-dense-200000.bin'for s in (11,22,33)]
    original=json.loads((DENSITY/'base/seed-11-config.json').read_bytes())
    buckets=Path(original['buckets'])
    for name,expected in original['bucket_hashes'].items():assert sha(buckets/name)==expected,'Frozen bucket changed'
    profile={k:original[k]for k in ('game','sizing')}
    config=ROOT/'evaluation-profile.json'
    if config.exists():assert json.loads(config.read_bytes())==profile
    else:jobs.save(config,profile)
    frozen=dict(format='zoom8-unknown-policy-attribution-frozen-v1',created_utc=datetime.now(timezone.utc).isoformat(),
        model_sha256={str(p):sha(p)for p in models},bucket_sha256=original['bucket_hashes'],game_profile=profile,deck_seed=SEED,clusters=CLUSTERS,
        variants=['uniform','fold_free_check'],trace_clusters=TRACE_CLUSTERS,
        algorithm_source_sha256=sha(Path('learning/zoom8_mccfr/src/bin/evaluate.rs')),
        prefix_control=dict(deck_seed=6060727,clusters=64,reference=str(DENSITY/'development-native.jsonl')),
        criteria='Significant rank_price_tree gain recovering at least half the deficit versus passive control supports a dominant coverage/fallback contributor there. Persistent material losses after intervention imply additional limitations; this is attribution, not a learned-policy promotion.',
        limits=dict(process_wall_seconds=TIME_CAP,result_bytes=DATA_CAP,peripheral_reserve_bytes=OUTSIDE_RESERVE,
            available_ram_min_bytes=4*1024**3,E_free_min_bytes=500*1024**3),
        teacher_used=False,new_training=0,reserved_final_deck_used=False,
        interpretation='Frozen positive policy rows unchanged. Conservative fallback is explicitly unlearned; no human-strength or strategy-quality PASS follows from a gain.')
    freeze=ROOT/'freeze.json'
    if freeze.exists():
        old=json.loads(freeze.read_bytes());frozen.pop('created_utc');old.pop('created_utc');assert old==frozen
    else:jobs.save(freeze,frozen)
    archive=BASE/'binaries';archive.mkdir(exist_ok=True)
    copy=archive/f'evaluate-{sha(EXE)}.exe'
    if not copy.exists():shutil.copyfile(EXE,copy)
    cargo=shutil.which('cargo');assert cargo
    build_env={'CARGO_TARGET_DIR':str(EXE.parent.parent),'CARGO_BUILD_JOBS':'2'}
    execute('build',[cargo,'build','--release','--locked','--offline','--manifest-path','learning/zoom8_mccfr/Cargo.toml','--bin','evaluate'],300,build_env)
    execute('tests',[cargo,'test','--locked','--offline','--manifest-path','learning/zoom8_mccfr/Cargo.toml','--bin','evaluate','--quiet'],120,build_env)
    prefix=ROOT/'prefix-control.jsonl'
    execute('prefix-control',[EXE,config,buckets,'64','6060727',prefix,*models],120,
        {'ZOOM8_UNKNOWN_POLICY':'uniform','ZOOM8_TRACE_CLUSTERS':str(TRACE_CLUSTERS),'ZOOM8_TRACE_OUTPUT':str(ROOT/'prefix-trace.jsonl')})
    proof=ROOT/'prefix-overlap.json'
    if not proof.exists():jobs.save(proof,prefix_overlap(prefix,DENSITY/'development-native.jsonl',models,64))
    else:assert json.loads(proof.read_bytes())['verified']
    for variant in ('uniform','fold_free_check'):
        execute(variant,[EXE,config,buckets,str(CLUSTERS),str(SEED),ROOT/f'{variant}.jsonl',*models],240,
            {'ZOOM8_UNKNOWN_POLICY':variant,'ZOOM8_TRACE_CLUSTERS':str(TRACE_CLUSTERS),'ZOOM8_TRACE_OUTPUT':str(ROOT/f'{variant}-trace.jsonl')})
        execute('summary-'+variant,[sys.executable,'-m','verification.zoom8_selfplay.score',ROOT/f'{variant}.jsonl',ROOT/f'{variant}-summary.json','--summary-only'],120)
    execute('compare',[sys.executable,'-m','verification.zoom8_selfplay.compare_unknown',ROOT/'uniform.jsonl',ROOT/'fold_free_check.jsonl',ROOT/'comparison.json'],180)
    jobs.save(ROOT/'completed.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),result_bytes=bytes_in(ROOT),
        process_wall_seconds=sum(json.loads(p.read_bytes())['wall_seconds']for p in LOGS.glob('*.result.json')),
        teacher_used=False,new_training=0,reserved_final_deck_used=False))


if __name__=='__main__':main()
