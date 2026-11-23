import json,gzip,sys,statistics,math
from pathlib import Path
def read(p):
 p=Path(p);return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
r=read(sys.argv[1]);old=read(sys.argv[2]);plan=read(sys.argv[3]);summary=read(sys.argv[4])
def tail(xs):
 xs=sorted(xs);n=math.ceil(len(xs)/10);return sum(xs[:n])/n/200
risk=r['terminal_risk'];delta_A=risk['C']['cvar10_bb']-risk['A']['cvar10_bb'];delta_B=risk['C']['cvar10_bb']-risk['B']['cvar10_bb']
# Each index selects one independent deck from every source/style/depth stratum.
# This is an auxiliary distribution of balanced 960-hand batch tail losses.
by_index={}
for row in r['raw_terminal_outcomes']:
 for c in row['clusters']:
  batch=by_index.setdefault(c['cluster_index'],[]);batch.extend(c['net_chips_by_rotation_arm'])
batch_deltas=[]
for nets in by_index.values():batch_deltas.append(tail([n[2] for n in nets])-tail([n[0] for n in nets]))
batch_mean=statistics.mean(batch_deltas);half=1.96*statistics.stdev(batch_deltas)/math.sqrt(len(batch_deltas))
threshold=plan['gates']['CVaR10_C_minus_A_and_B_min_bb']
fail=delta_A < threshold or delta_B < threshold
out={'strategy_result':'FAIL' if fail else 'INCONCLUSIVE','engineering_eval':{'illegal_actions':r['illegal_actions'],'settlement_conservation_errors':r['settlement_conservation_failures'],'complete_paired_clusters':r['completed_clusters'],'hero_hands_per_arm':r['hero_hands']},'formal_test':'NOT_RUN','formal_domain_opened':False,'formal_reason':'+3BB/100 power cost exceeds frozen resource limit; observed development tail risk fails frozen risk gate.','candidate_C_A_bb100':r['overall']['paired_bb100']['C-A'],'independent_source_regressions':{k:r['by_source'][k]['paired_bb100']['C-A'] for k in ['audit_behavior','rank_price_tree','categorical_budget']},'all_sources':r['by_source'],'by_style':r['by_style'],'by_depth':r['by_depth'],'candidate_cvar10_bb':risk['C']['cvar10_bb'],'teacher_cvar10_bb':risk['A']['cvar10_bb'],'B_cvar10_bb':risk['B']['cvar10_bb'],'cvar10_C_minus_A_bb':delta_A,'cvar10_C_minus_B_bb':delta_B,'required_cvar10_delta_min_bb':-2,'previous_development_tail_delta_A_bb':old['terminal_risk']['C']['cvar10_bb']-old['terminal_risk']['A']['cvar10_bb'],'auxiliary_balanced_batch_tail_check':{'independent_batches':len(batch_deltas),'hands_per_batch':len(next(iter(by_index.values()))),'mean_C_A_CVaR10_delta_bb':batch_mean,'normal95_for_batch_mean':[batch_mean-half,batch_mean+half],'batches_worse_than_minus2BB':sum(v < -2 for v in batch_deltas),'note':'This interval describes mean balanced-batch CVaR differences, not the global CVaR estimator.'},'power_cost':{k:v for k,v in summary.items() if k.startswith('estimated_') or k in ['cluster_C_A_bb100_variance','cumulative_development_wall_seconds']},'recommendation':'Do not promote practice-quality-v1 candidate to default; retain frozen Teacher while investigating tail losses. Updated NPC/environment mechanics are separate engineering deliverables.','scope':'Synthetic frozen opponents only; full net after rake. Large script profits do not establish human strength. Final development metrics are validation, not a one-shot formal blind PASS.'}
Path(sys.argv[5]).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
