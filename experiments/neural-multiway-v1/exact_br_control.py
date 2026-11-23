"""Exact-BR arithmetic fictitious-play CONTROL, not the neural NFSP algorithm.
No replay, neural RL, or supervised learning is used in this control.
"""
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

path=Path(__file__).with_name('references.py')
spec=importlib.util.spec_from_file_location('refs',path); ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
results={}
for game in ('matching_pennies','rock_paper_scissors','three_player_coordination'):
    payoff=getattr(ref,game)(); n=len(next(iter(payoff))); k=max(max(a) for a in payoff)+1
    runs=[]
    for seed in (11,22,33):
        rng=np.random.default_rng(seed); counts=np.ones((n,k)); curve=[]
        for step in range(1,10001):
            profile=counts/counts.sum(1,keepdims=True)
            # Exact expectation over opponents, without importing learner code.
            values=np.zeros((n,k))
            for actions in itertools.product(range(k),repeat=n):
                for p in range(n):
                    values[p,actions[p]]+=payoff[actions][p]*np.prod([profile[j,actions[j]] for j in range(n) if j!=p])
            chosen=[int(rng.choice(np.flatnonzero(np.isclose(v,v.max(),atol=1e-12,rtol=0)))) for v in values]
            for p,a in enumerate(chosen): counts[p,a]+=1
            if step in (100,1000,10000):
                curve.append(dict(iterations=step,**ref.normal_form_metrics(payoff,(counts/counts.sum(1,keepdims=True)).tolist(),constant_sum=n==2)))
        runs.append(dict(seed=seed,curve=curve))
    results[game]=runs
Path(__file__).with_name('exact-br-arithmetic-control.json').write_text(json.dumps(dict(scope=__doc__,runs=results),indent=2)+'\n')
