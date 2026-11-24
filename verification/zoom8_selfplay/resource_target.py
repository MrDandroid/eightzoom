"""One downward operational target after the recorded RAM stop; no algorithm change."""
from datetime import datetime,timezone
import json
import sys
from . import maturation as m
from . import jobs
from .campaign import latest,sha

TARGET=750000


def reduction(failure,target,original_target,outcomes_seen):
    assert failure['stop_reason']=='available_ram_below4GiB','Not an eligible resource-only stop'
    assert target==750000<original_target==1000000
    assert not outcomes_seen,'Do not select a target based on evaluation results'
    return dict(reason='actual_available_RAM_guard_stop',original_target=original_target,
                reduced_common_target=target,runtime_store_gb=4.0,original_1M_target_completed=False,
                algorithm_changed=False,acceptance_thresholds_changed=False,new_budget=False)


def prepare():
    failure_path=m.LOGS/'train-11-1000000.result.json'
    failure=json.loads(failure_path.read_bytes())
    original=json.loads((m.ROOT/'freeze.json').read_bytes())
    assert sha(m.EXE)==original['binary_sha256']
    assert sha(m.EXE.parent/'evaluate.exe')==original['evaluator_sha256']
    for path,expected in original['source_sha256'].items():assert sha(path)==expected
    for path,expected in original['config_sha256'].items():assert sha(path)==expected
    native=m.ROOT/'resource-target-native.jsonl';freeze=m.ROOT/'resource-target-freeze.json'
    change=reduction(failure,TARGET,1000000,native.exists()and not freeze.exists())
    parents={}
    for seed in m.SEEDS:
        checkpoint=m.ROOT/f'seed-{seed}'/'checkpoint-500000'
        marker=json.loads((checkpoint/'complete.json').read_bytes())
        assert marker['resident_snapshots']is True and marker['snapshot_count']==11
        assert marker['last_snapshot_iteration']==500000
        assert sha(checkpoint/'blueprint.bin')==marker['checkpoint_sha256']
        assert sha(checkpoint/'snapshots.sum')==marker['snapshot_sha256']
        assert latest(m.ROOT/f'seed-{seed}')[0]in (500000,TARGET)
        assert not (m.ROOT/f'seed-{seed}'/'checkpoint-1000000'/'complete.json').exists()
        parents[str(seed)]=marker
    amendment=dict(format='zoom8-resource-only-target-amendment-v1',**change,
        original_freeze_sha256=sha(m.ROOT/'freeze.json'),actual_failure_result_sha256=sha(failure_path),
        failure_sample=dict(stop_reason=failure['stop_reason'],wall_seconds=failure['wall_seconds'],
                            peak_process_rss=failure['sampled_peak_rss']),
        source_sha256=sha(__file__),parent500k=parents,teacher_used=False,
        development_deck_seed=m.DECK_SEED,development_clusters=m.CLUSTERS,
        reserved_final_deck_used=False,combined_budget='Original32GB new data plus3GB peripheral and30minute training wall remain shared, not reset.',
        interpretation='This is a documented partial completion due to host RAM. It is not a completed1M experiment; no outcomes had been generated when this common lower target was selected.')
    if freeze.exists():
        old=json.loads(freeze.read_bytes());old.pop('created_utc');assert old==amendment
    else:
        assert not (m.ROOT/'development-native.jsonl').exists()
        jobs.save(freeze,dict(created_utc=datetime.now(timezone.utc).isoformat(),**amendment))
    return native


def main():
    jobs.LOGS=m.LOGS
    native=prepare()
    for seed in m.SEEDS:
        run=m.ROOT/f'seed-{seed}';config=m.ROOT/f'seed-{seed}-config.json'
        if latest(run)[0]<TARGET:
            remaining=m.TRAIN_CAP-m.train_seconds();assert remaining>30
            m.space(5_000_000_000)
            name=f'train-{seed}-resource-target-{TARGET}'
            m.execute(name,[m.EXE,'train',config,run,str(TARGET),str(min(350,int(remaining)-10))],min(400,remaining),
                      {'ZOOM8_THREADS':'1','RAYON_NUM_THREADS':'1','ZOOM8_STORE_GB':'4.0'})
            terminal=json.loads((m.LOGS/f'{name}.stdout.log').read_text().splitlines()[-1])
            assert not terminal['resource_halt']and not terminal['store_full']
        assert latest(run)[0]==TARGET
        marker=json.loads((run/f'checkpoint-{TARGET}'/'complete.json').read_bytes())
        assert marker['resident_snapshots']is True and marker['snapshot_count']==16
        assert marker['last_snapshot_iteration']==TARGET
        policy=run/f'average-dense-{TARGET}.bin'
        if not policy.exists():
            m.space(4_200_000_000)
            m.execute(f'export-{seed}-resource-target-{TARGET}',[m.EXE,'export-average',run/f'checkpoint-{TARGET}',policy],300,{'RAYON_NUM_THREADS':'4'})
        m.verify_export(policy,run/f'checkpoint-{TARGET}')
    models=[m.SOURCE/'dense'/f'seed-{seed}'/'average-dense-200000.bin'for seed in m.SEEDS]
    models.extend(m.ROOT/f'seed-{seed}'/f'average-dense-{TARGET}.bin'for seed in m.SEEDS)
    cfg=m.ROOT/'seed-11-config.json';buckets=json.loads(cfg.read_bytes())['buckets']
    m.space(1_500_000_000)
    m.execute('evaluate-resource-target-native',[m.EXE.parent/'evaluate.exe',cfg,buckets,str(m.CLUSTERS),str(m.DECK_SEED),native,*models],600,
              {'ZOOM8_UNKNOWN_POLICY':'uniform'})
    m.execute('score-resource-target-native',[sys.executable,'-m','verification.zoom8_selfplay.score',native,m.ROOT/'resource-target-results.json','--summary-only'],180)
    m.execute('resource-target-root-support',[sys.executable,'-m','verification.zoom8_selfplay.root_probe',m.ROOT/'resource-target-root-support.json',
              *[m.ROOT/f'seed-{seed}'/f'checkpoint-{stage}'for seed in m.SEEDS for stage in (500000,TARGET)]],300)
    for seed in m.SEEDS:m.import_checkpoint(m.SOURCE/'dense'/f'seed-{seed}'/'checkpoint-200000',m.ROOT/f'seed-{seed}'/'checkpoint-200000')
    jobs.save(m.ROOT/'completed-partial.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        actual_common_iterations=TARGET,original_1M_target_completed=False,teacher_used=False,
        training_process_wall_seconds_including_original_attempt=m.train_seconds(),
        incremental_logical_data_plus_peripheral_growth=m.space(),reserved_final_deck_used=False,
        note='Resource-bound development comparison. Not a blind test or product promotion. No automatic further training.'))


if __name__=='__main__':main()
