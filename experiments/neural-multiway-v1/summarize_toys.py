"""Summarize pinned toy outputs; sampled-curve integrals are diagnostics, not proofs."""
from pathlib import Path
import hashlib
import json
import statistics

ROOT=Path(__file__).parent

def summarize_run(run):
    curve=run['curve']; final=curve[-1]
    def components(point,key):
        vals=[c[key] for c in point.get('components',[]) if c.get(key) is not None]
        return statistics.mean(vals) if vals else None
    def integrated(key):
        area=0.; duration=0.
        for a,b in zip(curve,curve[1:]):
            va=components(a,key); vb=components(b,key)
            if va is not None and vb is not None:
                dx=b['episodes']-a['episodes']; area+=dx*(va+vb)/2; duration+=dx
        return area/duration if duration else None
    return dict(game=run['game'],seed=run['seed'],episodes=final['episodes'],
                initial_uniform_nash_conv=curve[0]['nash_conv'],
                initial_random_nn_nash_conv=run.get('initial_random_average_metrics',{}).get('nash_conv'),
                final_nash_conv=final['nash_conv'],final_exploitability=final.get('exploitability'),
                final_br_gaps=[c['q_greedy_response_gap'] for c in final.get('components',[])],
                integrated_mean_br_gap=integrated('q_greedy_response_gap'),
                integrated_mean_behavior_br_gap=integrated('greedy_regret_vs_behavior'),
                final_sl_mae=[c['sl_mean_absolute_error'] for c in final.get('components',[])],
                integrated_mean_sl_mae=integrated('sl_mean_absolute_error'),
                actual_counts=run['counts'],elapsed_seconds=run['elapsed_seconds'])

result={'scope':'Actual CPU neural NFSP; finite diagnostic budget, no full-poker convergence claim',
        'metric_notes':{'nash_conv':'sum of exact unilateral deviation gains; lower better',
                        'exploitability':'NashConv/2 only two-player constant-sum; Kuhn ante units',
                        'initial':'training starts uniform average; separately recorded random pre-init NN baseline',
                        'integrated':'trapezoid average of sampled checkpoint curves; not per-step exact integral'},
        'outputs':{}}
for filename in ('toy-nfsp-50k.json','toy-nfsp-200k.json','toy-nfsp-replay2k-ablation.json','toy-nfsp-replay2048-controlled.json','toy-nfsp-kuhn-replay2048.json'):
    path=ROOT/filename
    if path.exists():
        data=json.loads(path.read_text())
        result['outputs'][filename]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'runs':[summarize_run(r) for r in data['runs']]}
result['source_sha256_at_summary']={str(p.relative_to(ROOT.parents[1])):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT.parents[1]/'neural_multiway/toy_nfsp.py',ROOT.parents[1]/'neural_multiway/test_toy_nfsp.py',ROOT/'references.py',ROOT/'exact_br_control.py')}
(ROOT/'toy-summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({name:[(r['game'],r['seed'],round(r['final_nash_conv'],5),r['integrated_mean_br_gap']) for r in output['runs']] for name,output in result['outputs'].items()},indent=2))
