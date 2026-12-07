"""Compare actual splitmix64 deal-initialization keys; no hands or trajectories generated."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def mix(x):
    x=x+np.uint64(0x9e3779b97f4a7c15)
    x=(x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return x^(x>>31)

def run():
    path=ROOT/'protocol.json'
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='8f1b22d0a79b9cc88bdaf6924d6cedd685f531bf84b25dfe04144e1e7250966f'
    protocol=json.loads(path.read_bytes())
    earlier=json.loads((ROOT.parent/'v6-flop-last-raiser-v1/qa/preflight_results.json').read_bytes())['reference_trials']
    streams={f'earlier_{k}':v for k,v in earlier.items()}
    previous=json.loads((ROOT.parent/'v6-150m-to-300m-local-validation/protocol.json').read_bytes())['primary_evaluation']
    streams['previous_150_300']=[previous['deck_seed'],previous['deck_clusters']]
    streams.update({k:[protocol[k]['deck_seed'],protocol[k]['clusters']] for k in ('fixture','development','holdout')})
    keys=[mix(np.uint64(seed)^mix(np.arange(n,dtype=np.uint64))) for seed,n in streams.values()]
    total=sum(x.size for x in keys)
    assert np.unique(np.concatenate(keys)).size==total
    return {'distinct_native_deal_keys':total,'duplicate_keys':0,'checked':streams,'protocol_sha256':sha}

if __name__=='__main__':
    print(json.dumps(run(), indent=2))
