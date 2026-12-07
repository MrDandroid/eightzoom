import json,gzip,collections
from pathlib import Path
d=Path(__file__).resolve().parent
src=d.parents[1]/'v6-overlap-attribution-100m/historical/seed-22.jsonl.gz'
record={}
counts=collections.Counter()
events=0
for line in (d/'qa-seed22.jsonl').open('rb'):
    r=json.loads(line)
    if r['type']!='cluster': continue
    for arm,a,b in [('LL','ll_ticks','ll_rake'),('LC','lc_ticks','lc_rake')]:
        record[arm,r['cluster'],r['field']]=r[a],r[b]
    nets=[0]*8; tots=[0]*8
    for e in r['events']:
        h=e['hero']
        nets[h]+=e['new_cf_ticks']-e['old_cf_ticks']
        tots[h]+=e['new_cf_rake']-e['old_cf_rake']
        counts[e['street'],e['facing']]+=1
        if e['pressure'] is not None:
            p=e['pressure']
            assert p['increment']==p['to']-p['previous'] and e['wager']==p['to'] and p['actor']!=h
        for a in ('old','new'):
            i=e[a+'_index']; w=e[a+'_probs']; m=e['menu']
            assert len(w)==len(m) and abs(sum(w)-1)<1e-5 and len(set(map(str,m)))==len(m)
            assert w[i]>0 and e[a+'_to']>=e['commit']
        events+=1
    assert all(net==b-a for net,b,a in zip(nets,r['ll_ticks'],r['lc_ticks']))
    assert all(net==b-a for net,b,a in zip(tots,r['ll_rake'],r['lc_rake']))
checked=0
with gzip.open(src,'rb') as f:
    for line in f:
        if not (b'"arm":"LL"' in line or b'"arm":"LC"' in line) or b'"type":"cluster"' not in line:continue
        r=json.loads(line)
        if r['cluster']>=512:continue
        assert record.pop((r['arm'],r['cluster'],r['field']))==(r['returns_ticks'],r['rake_ticks'])
        checked+=8
assert not record and checked==24576
print('arm-hand outcomes and rake exactly reproduced:',checked,'different-action nodes:',events,'street/facing:',dict(counts))
