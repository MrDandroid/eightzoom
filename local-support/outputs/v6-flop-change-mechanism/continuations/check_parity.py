"""Cross-check forced branches against independently coded trace on its own frozen deck."""
import concurrent.futures,csv,json
import numpy as np
from pathlib import Path
import run as cf
root=cf.here
qa=root/'parity'
qa.mkdir(exist_ok=True)
cf.here=qa
cf.deck=5387216490377541983
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(cf.run,cf.seeds))
scores=[]
for seed in cf.seeds:
    a=np.memmap(qa/f'seed-{seed}.bin',dtype='<i8',mode='r',shape=(cf.clusters,5,3,6))
    vals=np.asarray(a[:,:3,1,:2].sum(axis=(0,1)))
    with (root.parent/'probes/holdout'/f'seed-{seed}.tsv').open(encoding='utf8') as f:
        data=list(csv.DictReader(f,delimiter='\t'))
    expected=[sum(int(r[k]) for r in data) for k in ['bet_check','bet_check_delta_ticks']]
    assert vals.tolist()==expected,(seed,vals,expected)
    scores.append({'seed':seed,'events':expected[0],'delta_ticks':expected[1]})
(qa/'verified.json').write_text(json.dumps(scores,indent=2),'utf8');print(scores)

