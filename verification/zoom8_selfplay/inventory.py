"""Read committed progress and resource logs; never loads or changes a policy."""
import json
from datetime import datetime,timezone
from pathlib import Path
from .jobs import ROOT,LOGS,save


def inventory():
    seeds={}
    for seed in (11,22,33):
        directory=ROOT/f'seed-{seed}'
        records=[]
        for path in directory.glob('checkpoint-*/complete.json'):
            row=json.loads(path.read_text())
            records.append((path,row))
        if not records:continue
        records.sort(key=lambda p:p[1]['iteration'])
        segments={}
        for path,r in records:
            start=r['iteration']-r['stage_iterations']
            if start not in segments or segments[start]['iteration']<r['iteration']:
                segments[start]=r
        retained=[];cursor=0
        while cursor in segments:
            r=segments[cursor];retained.append(r)
            assert r['iteration']>cursor
            cursor=r['iteration']
        last=records[-1][1]
        assert cursor==last['iteration'], 'Retained training segments must form one checkpoint chain'
        seeds[str(seed)]=dict(iterations=cursor,player_traversals=cursor*8,
            committed_checkpoints=len(records),infosets=last['infosets'],slots=last['slots'],
            retained_nodes=sum(r['stage_nodes']for r in retained),
            retained_average_trigger_calls=sum(r['average_trigger_calls']for r in retained),
            retained_visits_by_street=[sum(r['visits_by_street'][s]for r in retained)for s in range(4)],
            retained_regret_updates_by_street=[sum(r['regret_update_calls_by_street'][s]for r in retained)for s in range(4)],
            stage_segments=[dict(start=r['iteration']-r['stage_iterations'],end=r['iteration'])for r in retained],
            complete_played_training_hands=None,
            raw_checkpoint=str(records[-1][0].parent),checkpoint_sha256=last['checkpoint_sha256'],
            snapshot_sha256=last.get('snapshot_sha256'))
    jobs=[dict(name=p.name,**json.loads(p.read_text()))for p in LOGS.glob('*.result.json')]
    files=[p for p in ROOT.rglob('*')if p.is_file()]
    return dict(created_utc=datetime.now(timezone.utc).isoformat(),phase='ongoing_development',seeds=seeds,
        model_root=str(ROOT),model_root_logical_file_bytes=sum(p.stat().st_size for p in files),
        measured_jobs=len(jobs),measured_job_wall_seconds_sum=sum(j['wall_seconds']for j in jobs),
        sampled_job_cpu_seconds_sum=sum(j['sampled_cpu_seconds']for j in jobs),
        sampled_peak_single_process_rss=max((j.get('largest_process_rss',j['sampled_peak_rss'])for j in jobs),default=0),
        sampled_peak_owned_tree_working_set_sum=max((j['sampled_peak_rss']for j in jobs if j.get('metric_scope')=='owned_process_tree'),default=None),
        measurement_scope_counts={scope:sum(j.get('metric_scope','legacy_launched_process')==scope for j in jobs)
            for scope in ('owned_process_tree','legacy_launched_process')},
        resource_stops=[dict(name=j['name'],reason=j['stop_reason'])for j in jobs if j['stop_reason']],
        limitations=['Wall time sums include overlapping jobs and do not equal elapsed project time.',
            'Active jobs are not included until their result is committed. RAM peaks are sampled every 0.5s.',
            'Legacy jobs measured only the launched process: Python launcher/compiler child costs were not fully counted. New owned_process_tree jobs include descendants; summed working sets can double-count shared pages.',
            'Logical file sizes do not independently measure physical disk allocation.',
            'Player traversals, visited decision nodes, and complete evaluation hands are distinct units.',
            'Training counts do not establish learning quality or human playing strength.'])


if __name__=='__main__':
    import sys
    result=inventory()
    save(sys.argv[1],result)
    print(json.dumps(dict(output=sys.argv[1],seeds={s:r['iterations']for s,r in result['seeds'].items()},
        measured_job_wall_seconds_sum=result['measured_job_wall_seconds_sum'],model_root_logical_file_bytes=result['model_root_logical_file_bytes'])))
