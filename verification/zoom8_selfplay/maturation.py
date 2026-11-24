"""Bounded continuation of existing dense200k self-play; native-only judge."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from . import jobs
from .campaign import latest,sha

BASE=jobs.ROOT
SOURCE=BASE/'averaging-density-v1'
ROOT=BASE/'dense-maturation-v1'
LOGS=Path('experiments/generated/zoom8-dense-maturation-v1')
EXE=jobs.EXE
SEEDS=(11,22,33)
STAGES=(500000,1000000)
TRAIN_CAP=1800
ROOT_CAP=32_000_000_000
OUTSIDE_RESERVE=3_000_000_000
DECK_SEED=6060797
CLUSTERS=8192
OPERATIONAL_FIELDS={'planned_iterations','memory_gb','checkpoint_every','resident_snapshots'}


def continuation_config(original):
    candidate=json.loads(json.dumps(original))
    assert candidate['format']=='zoom8-selfplay-config-v3'
    assert candidate['threads']==1 and candidate['extra_average_interval']==10 and candidate['snapshot_every']==50000
    candidate.update(planned_iterations=1000000,memory_gb=5.3,checkpoint_every=500000,resident_snapshots=True)
    assert all(candidate[key]==value for key,value in original.items()if key not in OPERATIONAL_FIELDS)
    return candidate


def import_checkpoint(source,destination):
    """Hardlinks are read-only by contract: all later checkpoints use new paths."""
    source,destination=Path(source),Path(destination)
    metadata=json.loads((source/'complete.json').read_bytes())
    assert metadata['iteration']==200000
    assert sha(source/'blueprint.bin')==metadata['checkpoint_sha256']
    snapshot=metadata.get('snapshot_sha256')
    if snapshot:assert sha(source/'snapshots.sum')==snapshot
    if destination.exists():
        assert json.loads((destination/'complete.json').read_bytes())==metadata
        assert sha(destination/'blueprint.bin')==metadata['checkpoint_sha256']
        if snapshot:assert sha(destination/'snapshots.sum')==snapshot
        return metadata
    destination.mkdir(parents=True)
    # No copy/overwrite fallback: volume or hardlink errors stop before training.
    for name in ('blueprint.bin','snapshots.sum'):
        if (source/name).exists():os.link(source/name,destination/name)
    shutil.copyfile(source/'complete.json',destination/'complete.json')
    return metadata


def tree_bytes(path):
    return sum(p.stat().st_size for p in path.rglob('*')if p.is_file())if path.exists()else 0


def incremental_bytes(root,source,seeds):
    used=tree_bytes(root)
    for seed in seeds:
        for name in ('blueprint.bin','snapshots.sum'):
            candidate=root/f'seed-{seed}'/'checkpoint-200000'/name
            parent=source/'dense'/f'seed-{seed}'/'checkpoint-200000'/name
            if candidate.exists():
                assert os.path.samefile(candidate,parent),'Imported raw file must remain the identical immutable hardlink'
                used-=candidate.stat().st_size
    return used


def space(reserve=0):
    used=incremental_bytes(ROOT,SOURCE,SEEDS)
    baseline=json.loads((ROOT/'outside-disk-baseline.json').read_bytes())
    growth=sum(max(0,tree_bytes(Path(path))-size)for path,size in baseline.items())
    # Existing verified same-file hardlinks allocate no new data. New logical bytes
    # are conservative for all other files; NTFS metadata/rounding is not measured.
    if used+reserve>ROOT_CAP or growth>OUTSIDE_RESERVE:
        raise RuntimeError('Bounded continuation disk cap; preserve all artifacts and stop')
    return used+growth


def verify_export(policy,checkpoint):
    policy,checkpoint=Path(policy),Path(checkpoint)
    sidecar=Path(str(policy)+'.export.json');assert sidecar.exists(),'Incomplete policy publication'
    metadata=json.loads(sidecar.read_bytes());committed=json.loads((checkpoint/'complete.json').read_bytes())
    assert metadata['mode']=='average_or_uniform'
    # Rust canonicalize emits Windows extended-length paths (\\?\E:\...).
    # Filesystem identity handles this alias without weakening source binding.
    assert os.path.samefile(metadata['source'],checkpoint)
    assert metadata['iteration']==committed['iteration']
    assert metadata['checkpoint_sha256']==committed['checkpoint_sha256']
    assert metadata['snapshot_sha256']==committed['snapshot_sha256']
    assert metadata['policy_sha256']==sha(policy)
    return metadata


def train_seconds():
    return sum(json.loads(p.read_bytes())['wall_seconds']for p in LOGS.glob('train-*.result.json'))


def execute(name,command,seconds=300,environment=None):
    marker=LOGS/(name+'.result.json')
    if marker.exists():
        result=json.loads(marker.read_bytes());assert result['command']==list(map(str,command))
    else:
        result=jobs.job(name,command,seconds,environment,
                        resource_guard=lambda:'continuation_disk_cap'if space()>ROOT_CAP+OUTSIDE_RESERVE else None)
    assert result['exit_code']==0 and not result['stop_reason'],f'Bounded stop at {name}; retain outputs and inspect'
    space()
    return result


def prepare():
    ROOT.mkdir(exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True);jobs.LOGS=LOGS
    baseline=ROOT/'outside-disk-baseline.json'
    if not baseline.exists():jobs.save(baseline,{str(p):tree_bytes(p)for p in (LOGS,BASE/'binaries',EXE.parent.parent)})
    configs={};parents={}
    for seed in SEEDS:
        original=json.loads((SOURCE/'dense'/f'seed-{seed}-config.json').read_bytes())
        config=continuation_config(original)
        path=ROOT/f'seed-{seed}-config.json'
        if path.exists():assert json.loads(path.read_bytes())==config
        else:jobs.save(path,config)
        configs[seed]=path
        parent=SOURCE/'dense'/f'seed-{seed}'/'checkpoint-200000'
        parents[str(seed)]=import_checkpoint(parent,ROOT/f'seed-{seed}'/'checkpoint-200000')
    cfg=json.loads(configs[11].read_bytes());buckets=Path(cfg['buckets'])
    for name,expected in cfg['bucket_hashes'].items():assert sha(buckets/name)==expected
    frozen=dict(format='zoom8-dense-maturation-frozen-v1',seeds=SEEDS,stages=STAGES,
        config_sha256={str(p):sha(p)for p in configs.values()},parent_checkpoint_metadata=parents,
        binary_sha256=sha(EXE),evaluator_sha256=sha(EXE.parent/'evaluate.exe'),
        source_sha256={str(p):sha(p)for p in sorted(Path('learning/zoom8_mccfr/src').rglob('*.rs'))},
        bucket_sha256=cfg['bucket_hashes'],development_deck_seed=DECK_SEED,development_clusters=CLUSTERS,
        reserved_final_deck_used=False,teacher_used=False,
        invariant='Same serial dense trajectory,game,menu,regret rules,primary and auxiliary RNG domains,phi10 and postflop snapshot50k. Operational Store capacity and checkpoint I/O only change.',
        criteria=dict(learning_signal='At least2 of3 seeds positive1M-minus200k; pooled nominal95% interval lower above0 and gain at least25BB/100.',
                      risk='No material CVaR10 deterioration; no source/style hidden behind pooled mean. Existing +/- risk thresholds are not relaxed.',
                      product='Learning signal is not product promotion. Require source robustness, sound risk and independent final test before replacement. Teacher comparison is not a correctness criterion.'),
        runtime_store_budget_gb_by_target={'500000':3.8,'1000000':5.3},
        limits=dict(training_process_wall_seconds=TRAIN_CAP,new_logical_root_bytes_excluding_existing_same_file_hardlinks=ROOT_CAP,
                    peripheral_bytes=OUTSIDE_RESERVE,minimum_available_ram=4*1024**3,minimum_E_free=500*1024**3,
                    new_api_dollars=0,paid_server=False),
        interpretation='Developmental learning curve; nominal joint-deck cluster intervals without sequential/multiplicity guarantee. Synthetic opponents and fixed menu do not establish human skill or off-menu robustness.')
    frozen=json.loads(json.dumps(frozen));path=ROOT/'freeze.json'
    if path.exists():
        old=json.loads(path.read_bytes());old.pop('created_utc');assert old==frozen
    else:jobs.save(path,dict(created_utc=datetime.now(timezone.utc).isoformat(),**frozen))
    return configs


def main():
    capability=json.loads(subprocess.check_output([str(EXE),'capabilities'],text=True))
    assert capability['resident_snapshots']is True,'Build and test the new operational I/O binary before continuation'
    configs=prepare()
    archive=BASE/'binaries';archive.mkdir(exist_ok=True)
    for binary in (EXE,EXE.parent/'evaluate.exe'):
        destination=archive/f'{binary.stem}-{sha(binary)}.exe'
        if not destination.exists():shutil.copyfile(binary,destination)
    for stage in STAGES:
        for seed in SEEDS:
            run=ROOT/f'seed-{seed}'
            if latest(run)[0]<stage:
                remaining=TRAIN_CAP-train_seconds()
                if remaining<30:raise RuntimeError('30minute continuation training cap reached')
                space(6_300_000_000)
                result=execute(f'train-{seed}-{stage}',[EXE,'train',configs[seed],run,str(stage),str(min(550,int(remaining)-10))],
                               min(600,remaining),{'ZOOM8_THREADS':'1','RAYON_NUM_THREADS':'1',
                                                     'ZOOM8_STORE_GB':'3.8'if stage==500000 else'5.3'})
                terminal=json.loads((LOGS/f'train-{seed}-{stage}.stdout.log').read_text().splitlines()[-1])
                if terminal.get('store_full')or terminal.get('resource_halt')or latest(run)[0]!=stage:
                    raise RuntimeError('Continuation failed resource/target gate; retain last committed checkpoint')
            committed=json.loads((run/f'checkpoint-{stage}'/'complete.json').read_bytes())
            assert committed['resident_snapshots']is True
            assert committed['last_snapshot_iteration']==stage
            assert committed['snapshot_count']==stage//50000+1 # initial10k snapshot, then50k boundaries
            # Preserve the500k raw checkpoint, but export only1M to fit35GB combined.
            if stage!=STAGES[-1]:continue
            policy=run/f'average-dense-{stage}.bin'
            if not policy.exists():
                space(5_200_000_000)
                execute(f'export-{seed}-{stage}',[EXE,'export-average',run/f'checkpoint-{stage}',policy],300,{'RAYON_NUM_THREADS':'4'})
            verify_export(policy,run/f'checkpoint-{stage}')
    models=[SOURCE/'dense'/f'seed-{seed}'/'average-dense-200000.bin'for seed in SEEDS]
    models.extend(ROOT/f'seed-{seed}'/f'average-dense-{STAGES[-1]}.bin'for seed in SEEDS)
    cfg=configs[11];buckets=Path(json.loads(cfg.read_bytes())['buckets']);native=ROOT/'development-native.jsonl'
    space(1_500_000_000)
    execute('evaluate-native',[EXE.parent/'evaluate.exe',cfg,buckets,str(CLUSTERS),str(DECK_SEED),native,*models],600,
            {'ZOOM8_UNKNOWN_POLICY':'uniform'})
    execute('score-native',[sys.executable,'-m','verification.zoom8_selfplay.score',native,ROOT/'native-results.json','--summary-only'],180)
    execute('root-support',[sys.executable,'-m','verification.zoom8_selfplay.root_probe',ROOT/'root-support.json',
                            *[ROOT/f'seed-{seed}'/f'checkpoint-{stage}'for seed in SEEDS for stage in STAGES]],300)
    # Reverify immutable parents after every new trajectory/export/evaluation.
    for seed in SEEDS:import_checkpoint(SOURCE/'dense'/f'seed-{seed}'/'checkpoint-200000',ROOT/f'seed-{seed}'/'checkpoint-200000')
    jobs.save(ROOT/'completed.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        process_training_wall_seconds=train_seconds(),logical_root_plus_peripheral_growth=space(),
        teacher_used=False,reserved_final_deck_used=False,
        note='Native-only development; no automatic promotion or training beyond1M. Raw per-query provenance not repeated by summary-only scoring.'))


if __name__=='__main__':main()
