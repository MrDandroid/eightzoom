"""Same dense serial trajectory750k→1M with tested bounded resource I/O."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from . import jobs,maturation
from .campaign import latest,sha

ROOT=jobs.ROOT/'resource-io-v2'
RUNS=ROOT/'training'
LOGS=Path('experiments/generated/zoom8-resource-io-v2')
EXE=jobs.EXE
SEEDS=(11,22,33)
TARGET=1000000
CLUSTERS=8192
DECK_SEED=6060867
MAX_DATA=30_000_000_000
MAX_OUTSIDE=2_000_000_000
MAX_TRAIN_SECONDS=1800 # shared with all original attempts, not reset
MAX_JOB_WALL=1800 # includes this directory's storage-preparation/fixture jobs
CONFIG_IO_FIELDS={'resident_snapshots','streamed_sparse_snapshots','checkpoint_every'}
RUNTIME={'ZOOM8_THREADS':'1','RAYON_NUM_THREADS':'1','ZOOM8_STORE_GB':'4.45',
         'ZOOM8_INDEX_GB':'2.60','ZOOM8_ARENA_GB':'1.85','ZOOM8_INDEX_GUARD_PCT':'80'}


def configuration(before):
    result=json.loads(json.dumps(before))
    assert result['threads']==1 and result['planned_iterations']==TARGET
    assert result['snapshot_every']==50000 and result['extra_average_interval']==10
    result.update(resident_snapshots=False,streamed_sparse_snapshots=True,checkpoint_every=250000)
    assert all(result[key]==value for key,value in before.items()if key not in CONFIG_IO_FIELDS)
    return result


def import_parent(source,destination):
    source,destination=Path(source),Path(destination)
    metadata=json.loads((source/'complete.json').read_bytes())
    assert metadata['iteration']==750000
    assert metadata['snapshot_count']==16 and metadata['last_snapshot_iteration']==750000
    assert sha(source/'blueprint.bin')==metadata['checkpoint_sha256']
    assert sha(source/'snapshots.sum')==metadata['snapshot_sha256']
    if destination.exists():
        assert json.loads((destination/'complete.json').read_bytes())==metadata
        assert os.path.samefile(source/'blueprint.bin',destination/'blueprint.bin')
        assert os.path.samefile(source/'snapshots.sum',destination/'snapshots.sum')
    else:
        destination.mkdir(parents=True)
        for name in ('blueprint.bin','snapshots.sum'):os.link(source/name,destination/name)
        shutil.copyfile(source/'complete.json',destination/'complete.json')
    return metadata


def tree_bytes(path):return sum(p.stat().st_size for p in path.rglob('*')if p.is_file())if path.exists()else 0


def new_data_bytes():
    size=tree_bytes(ROOT)
    for seed in SEEDS:
        parent=maturation.ROOT/f'seed-{seed}'/'checkpoint-750000'
        for name in ('blueprint.bin','snapshots.sum'):
            target=RUNS/f'seed-{seed}'/'checkpoint-750000'/name
            if target.exists():
                assert os.path.samefile(target,parent/name)
                size-=target.stat().st_size
    return size


def space(reserve=0):
    baseline=json.loads((ROOT/'continuation-outside-baseline.json').read_bytes())
    growth=sum(max(0,tree_bytes(Path(path))-size)for path,size in baseline.items())
    current=new_data_bytes()
    assert current+reserve<=MAX_DATA and growth<=MAX_OUTSIDE,'New resource phase artifact cap reached'
    assert shutil.disk_usage(jobs.ROOT.anchor).free>=500*1024**3+reserve,'Insufficient safe room for the next bounded write'
    return current+growth


def train_seconds():
    return maturation.train_seconds()+sum(json.loads(p.read_bytes())['wall_seconds']for p in LOGS.glob('train-*.result.json'))


def job_wall():return sum(json.loads(p.read_bytes())['wall_seconds']for p in LOGS.glob('*.result.json'))


def execute(name,command,seconds=300,environment=None):
    marker=LOGS/(name+'.result.json')
    if marker.exists():
        result=json.loads(marker.read_bytes());assert result['command']==list(map(str,command))
    else:
        remaining=MAX_JOB_WALL-job_wall();assert remaining>5
        result=jobs.job(name,command,min(seconds,remaining),environment,resource_guard=lambda:
                        'resource_continuation_data_cap'if space()>MAX_DATA+MAX_OUTSIDE else None)
    assert result['exit_code']==0 and not result['stop_reason'],'Resource continuation stopped; preserve committed anchors'
    space()
    return result


def prepare():
    ROOT.mkdir(exist_ok=True);RUNS.mkdir(exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True);jobs.LOGS=LOGS
    storage=json.loads((ROOT/'storage-preparation-completed.json').read_bytes())
    assert storage['ready_for_new_phase']and storage['original_logical_bytes_and_hashes_unchanged']
    assert storage['old_models_deleted']==storage['system_configuration_changes']==0
    assert shutil.disk_usage(jobs.ROOT.anchor).free>=500*1024**3
    capability=json.loads(subprocess.check_output([str(EXE),'capabilities'],text=True))
    assert capability['streamed_sparse_snapshots']and capability['custom_store_geometry']
    assert capability['serial_index_guard_max_pct']==80
    baseline=ROOT/'continuation-outside-baseline.json'
    if not baseline.exists():jobs.save(baseline,{str(p):tree_bytes(p)for p in (LOGS,jobs.ROOT/'binaries',EXE.parent.parent)})
    configs={};parents={}
    for seed in SEEDS:
        before=json.loads((maturation.ROOT/f'seed-{seed}-config.json').read_bytes())
        config=configuration(before);path=ROOT/f'seed-{seed}-config.json'
        if path.exists():assert json.loads(path.read_bytes())==config
        else:jobs.save(path,config)
        configs[seed]=path
        parents[str(seed)]=import_parent(maturation.ROOT/f'seed-{seed}'/'checkpoint-750000',RUNS/f'seed-{seed}'/'checkpoint-750000')
    cfg=json.loads(configs[11].read_bytes())
    for name,expected in cfg['bucket_hashes'].items():assert sha(Path(cfg['buckets'])/name)==expected
    frozen=dict(format='zoom8-same-trajectory-resource-continuation-v2',seeds=SEEDS,target=TARGET,
        parents750k=parents,config_sha256={str(p):sha(p)for p in configs.values()},runtime_environment=RUNTIME,
        source_sha256={str(p):sha(p)for p in sorted(Path('learning/zoom8_mccfr/src').rglob('*.rs'))},
        binary_sha256={p.name:sha(p)for p in (EXE,EXE.parent/'evaluate.exe')},
        controller_sha256=sha(Path(__file__)),scorer_sha256=sha(Path('verification/zoom8_selfplay/score.py')),
        storage_preparation_sha256=sha(ROOT/'storage-preparation-completed.json'),
        dataset=dict(development_deck_seed=DECK_SEED,clusters=CLUSTERS,reserved_final_deck_used=False),
        invariants='Identical750kparents and serial iteration RNG, game/menu/payoffs, preflop phi10 and50kpostflop folds; only Store geometry/resource halt threshold and snapshot I/O change. All old versions and weights retained.',
        primary='Paired complete net hand returns1M-minus750k on new common development decks;200k included as learning-curve context, never substitutes for last-step gain.',
        criteria=dict(min_last_step_gain_bb100=25,nominal_ci95_lower_above=0,min_positive_seeds=2,
                      max_cvar10_deterioration_bb=2,report_all_three_sources=True,
                      product='No promotion from learning gain alone; severe source/risk weaknesses still disqualify. No human-strength claim.'),
        limits=dict(new_data_bytes=MAX_DATA,new_peripheral_bytes=MAX_OUTSIDE,
            shared_original_training_process_seconds=MAX_TRAIN_SECONDS,this_phase_job_wall_seconds=MAX_JOB_WALL,
            available_ram_min_bytes=4*1024**3,E_free_min_bytes=500*1024**3,api_dollars=0),
        teacher_used=False,new_algorithm=False,automatic_beyond_1M=False)
    frozen=json.loads(json.dumps(frozen));path=ROOT/'continuation-freeze.json'
    if path.exists():
        old=json.loads(path.read_bytes());old.pop('created_utc');assert old==frozen
    else:
        assert shutil.disk_usage(jobs.ROOT.anchor).free>=500*1024**3+MAX_DATA+MAX_OUTSIDE
        jobs.save(path,dict(created_utc=datetime.now(timezone.utc).isoformat(),**frozen))
    return configs


def main():
    configs=prepare();archive=jobs.ROOT/'binaries';archive.mkdir(exist_ok=True)
    for binary in (EXE,EXE.parent/'evaluate.exe'):
        archived=archive/f'{binary.stem}-{sha(binary)}.exe'
        if not archived.exists():shutil.copyfile(binary,archived)
    for seed in SEEDS:
        run=RUNS/f'seed-{seed}'
        for attempt in (1,2):
            if latest(run)[0]==TARGET:break
            name=f'train-{seed}-{TARGET}-attempt{attempt}'
            previous=LOGS/(name+'.result.json')
            if previous.exists():
                result=json.loads(previous.read_bytes())
                assert result['exit_code']==0 and not result['stop_reason'],'A resource/error stop must not be silently retried'
                terminal=json.loads((LOGS/f'{name}.stdout.log').read_text().splitlines()[-1])
                assert not terminal['resource_halt']and not terminal['store_full']
                continue
            remaining=MAX_TRAIN_SECONDS-train_seconds();assert remaining>30
            space(6_300_000_000)
            execute(name,[EXE,'train',configs[seed],run,str(TARGET),str(min(350,int(remaining)-10))],min(400,remaining),RUNTIME)
            terminal=json.loads((LOGS/f'{name}.stdout.log').read_text().splitlines()[-1])
            assert not terminal['resource_halt']and not terminal['store_full']
        assert latest(run)[0]==TARGET
        marker=json.loads((run/f'checkpoint-{TARGET}'/'complete.json').read_bytes())
        assert marker['snapshot_storage_mode']=='streamed_sparse'and marker['snapshot_count']==21
        assert marker['last_snapshot_iteration']==TARGET and marker['runtime_threads']==1
        assert marker['runtime_index_guard_pct']==80
        assert marker['runtime_allocated_index_gb']<=2.60+1e-8 and marker['runtime_allocated_arena_gb']<=1.85+1e-8
        policy=run/f'average-dense-{TARGET}.bin'
        if not policy.exists():
            space(5_200_000_000)
            execute(f'export-{seed}-{TARGET}',[EXE,'export-average',run/f'checkpoint-{TARGET}',policy],300,{'RAYON_NUM_THREADS':'4'})
        maturation.verify_export(policy,run/f'checkpoint-{TARGET}')
    models=[maturation.SOURCE/'dense'/f'seed-{s}'/'average-dense-200000.bin'for s in SEEDS]
    models.extend(maturation.ROOT/f'seed-{s}'/'average-dense-750000.bin'for s in SEEDS)
    models.extend(RUNS/f'seed-{s}'/f'average-dense-{TARGET}.bin'for s in SEEDS)
    cfg=configs[11];buckets=json.loads(cfg.read_bytes())['buckets'];native=ROOT/'development-native.jsonl'
    space(1_500_000_000)
    execute('evaluate-native',[EXE.parent/'evaluate.exe',cfg,buckets,str(CLUSTERS),str(DECK_SEED),native,*models],600,{'ZOOM8_UNKNOWN_POLICY':'uniform'})
    execute('score-native',[sys.executable,'-m','verification.zoom8_selfplay.score',native,ROOT/'native-results.json','--summary-only'],180)
    for seed in SEEDS:import_parent(maturation.ROOT/f'seed-{seed}'/'checkpoint-750000',RUNS/f'seed-{seed}'/'checkpoint-750000')
    jobs.save(ROOT/'continuation-completed.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        iterations_per_seed=TARGET,shared_training_process_wall_seconds=train_seconds(),phase_jobs_wall_seconds=job_wall(),
        new_logical_data_plus_peripheral_bytes=space(),teacher_used=False,reserved_final_deck_used=False,
        note='New resource implementation completed the same learned trajectory. Original1M RAM stop and750k results remain untouched. No automatic larger training.'))


if __name__=='__main__':main()
