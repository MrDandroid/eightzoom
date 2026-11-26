"""Measured read-only results and explicitly non-measured 1M forecasts."""
import json,math,time
from pathlib import Path
from . import capacity1m as c
from .growth_disk import allocation_bytes
from .readiness_calibration import write_new

def project_usage(values):
    stages=(200000,300000,500000)
    if set(values)!=set(stages)or any(values[b]<values[a]for a,b in zip(stages,stages[1:])):raise ValueError('monotone measured200/300/500k required')
    slopes=[(values[b]-values[a])/(b-a)for a,b in zip(stages,stages[1:])]
    return dict(low=math.ceil(values[500000]+min(slopes)*500000),high=math.ceil(values[500000]+max(slopes)*500000),target=1000000,measured=False)
def read(p):return json.loads(p.read_bytes())
def last_boundary(path,stage):
    rows=[r for r in map(json.loads,path.read_text().splitlines())if r.get('event')=='growth-boundary'and r['boundary']==stage]
    if len(rows)!=1:raise ValueError('unique measured boundary required')
    return rows[0]
def report():
    root=c.ROOT
    if read(root/'result.json')['conclusion']!='PASS':raise ValueError('capacity pilot not passed')
    model=read(c.SOURCE/'seed-33/manifest-500000.json')
    c.validate_records(model)
    stages={n:last_boundary(Path('E:/eightzoom/outputs')/name/'jobs'/f'train-33-{n}.stderr.log',n)for n,name in[(200000,'zoom8-growth200k-v1'),(300000,'zoom8-growth300k-v1-r2'),(500000,'zoom8-growth500k-v1-r3')]}
    usage={field:project_usage({n:r[field]for n,r in stages.items()})for field in ['used_slots','infosets']}
    current={k:dict(logical=Path(r['path']).stat().st_size,allocated=allocation_bytes(Path(r['path'])))for k,r in dict(raw=model['raw_proofs']['500000'],mean=model['post_model'],sums=model['post_sums'],archive=model['storage_archive']).items()}
    # Extrapolate index/arena content size; compression ratios and archive growth
    # can change. This range is a planning scenario, not an admission guarantee.
    bundle={}
    for bound in ['low','high']:
        used=usage['used_slots'][bound];keys=usage['infosets'][bound]
        logical=dict(raw=18*keys+4*used,mean=18*keys+4*used,sums=8*used,archive=current['archive']['logical']*2)
        bundle[bound]=math.ceil(sum(logical[k]*current[k]['allocated']/current[k]['logical']for k in logical))
    metrics={p.stem.removesuffix('.result'):read(p)for p in(root/'jobs').glob('*.result.json')}
    for name,r in metrics.items():
        samples=list(map(json.loads,(root/'jobs'/f'{name}.resources.jsonl').read_text().splitlines()))
        r['observed_cpu_seconds']=max((s['cpu_seconds']for s in samples),default=0)
    watcher=read(root/'parent-watchdog-result.json');sentinel=read(root/'sentinel-watchdog-result.json')
    if watcher['stop']or sentinel['stop']:raise ValueError('monitor stop overrides capacity result')
    charged=c.added();g=c.jobs.GIB
    forecasts=dict(usage=usage,allocation_slots=1<<29,index_capacity=read(root/'raw.json')['index_capacity'],
        arena_stop_slots=.8*(1<<29),index_stop_keys=.65*read(root/'raw.json')['index_capacity'],
        physical_next_seed_bundle_bytes=bundle,three_seed_extra_artifacts_bytes={k:3*v for k,v in bundle.items()},
        caveat='historical slopes and current compression;not a prediction interval;not1M measurement;archive growth and save/export peaks unvalidated')
    value=dict(capacity_conclusion='PASS',one_million_training_admission='NOT_ADMITTED',training_readiness='INCONCLUSIVE',
        reason='current cumulative20GiB leaves insufficient room for projected new checkpoints;1M runtime and save/export memory peak remain unmeasured',
        measured=metrics,aggregate=watcher,sentinel=sentinel,raw=read(root/'raw.json'),mean=read(root/'mean.json'),live=read(root/'live.json'),
        current_files=current,measured_boundary_rows=stages,forecasts=forecasts,charged_physical_bytes=charged,remaining_physical_bytes=20*g-charged,
        cumulative_scope='all five earlier300/500k roots+newroot+build growth from original300k baseline',
        source_integrity=read(root/'source-integrity.json'),new_training_iterations=0,
        limitations=['largest seed only','source state is500k','no training traversal','no1M saving/export test','memory allocation preflight is not full peak prediction','no new strategy/human strength evidence'],
        finished_epoch=time.time())
    write_new(root/'delivery.json',value)
    print(json.dumps(dict(capacity='PASS',admission=value['one_million_training_admission'],peak_rss_GiB=watcher['peak_tree_rss_including_controller']/g,
        minimum_available_GiB=watcher['min_available_ram']/g,charged_GiB=charged/g,remaining_GiB=(20*g-charged)/g,
        forecasts=forecasts),indent=2))
if __name__=='__main__':report()
