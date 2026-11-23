"""Read immutable Windows Release development raw; estimate, never launch, formal work."""
import json,math,sys,statistics,gzip
from pathlib import Path
input_path=Path(sys.argv[1]);raw=json.loads(gzip.decompress(input_path.read_bytes()) if input_path.suffix=='.gz' else input_path.read_bytes());protocol=json.loads(Path(sys.argv[2]).read_text())
if raw.get('format')=='zoom8-practice-quality-matched-dev-v1':
 for arm in raw['timing'].values():
  for part in [arm,*arm.get('by_street',{}).values()]:
   for key in ['range_attempted','range_used','empty_ranges','uniform_ranges','cold_ranges','low_confidence_ranges']:part[key]=None
for name,arm in raw['timing'].items():
 if name!='C':
  for part in [arm,*arm.get('by_street',{}).values()]:
   for key in ['model_sensitive','model_sensitive_rate','low_confidence','low_confidence_rate']:part[key]=None
rows=raw['raw_terminal_outcomes'];clusters=[];by_cell=[]
for row in rows:
 vals=[(r['cluster_net_chips_by_arm'][2]-r['cluster_net_chips_by_arm'][0])/200/8*100 for r in row['clusters']]
 clusters.extend(vals)
 if len(vals)>=2:by_cell.append(statistics.variance(vals))
# Engine uses200chips/BB. Export verified constant in raw inputs for reproducibility.
variance=statistics.variance(clusters) if len(clusters)>=2 else None
balanced=all(len(r['clusters'])>=2 for r in rows)
# Conservative between-stratum variance retained in planning rather than discounted.
need=math.ceil(1.25*(1.96+0.841621)**2*variance/9) if variance is not None else None
if need:need=max(240,math.ceil(need/240)*240)
rate=raw['throughput']['measured_clusters_per_second']
seconds=need/rate if need and rate else None
mean=statistics.mean(clusters) if clusters else None
prior_wall=float(sys.argv[4]) if len(sys.argv)>4 else 0.
remaining=protocol['total_evaluation_seconds_cap']-prior_wall-raw['throughput']['wall_seconds']
authorized=bool(balanced and mean is not None and mean>0 and seconds and seconds<=remaining)
summary={'formal_claim_classification':'INCONCLUSIVE','development_only':True,'formal_run':False,'formal_domain_opened':False,'complete_balanced_development':balanced,'completed_clusters':len(clusters),'strata':len(rows),'mean_C_A_bb100':mean,'cluster_C_A_bb100_variance':variance,'estimated_clusters_for_80pct_power_at_3bb100':need,'estimated_formal_wall_seconds':seconds,'remaining_evaluation_budget_seconds':remaining,'prior_development_wall_seconds':prior_wall,'cumulative_development_wall_seconds':prior_wall+raw['throughput']['wall_seconds'],'would_meet_basic_entry':authorized,'entry_reason':'No formal launch from this reporting script; requires positive dev signal, complete strata, power, risk checks, frozen executable and independent domain. Incomplete or costly development stays INCONCLUSIVE.','overall':raw['overall'],'by_source':raw['by_source'],'by_style':raw['by_style'],'by_depth':raw['by_depth'],'by_street_conditional':raw['by_street_conditional'],'by_cohort':raw['by_cohort'],'terminal_risk':raw['terminal_risk'],'timing':raw['timing'],'throughput':raw['throughput'],'illegal_actions':raw['illegal_actions'],'settlement_conservation_failures':raw['settlement_conservation_failures'],'limitations':['Synthetic sources only; no human strength inference.', 'C uses a fresh individual profile each Hero rotation and learns current-hand public actions; warm/cold effects mainly describe frozen legacy and B warmup. No C warm-start benefit is claimed.','Street results are terminal net conditional on A reaching that street, not additive per-street profit.','Source3/4 are NPC model stress tests, not independent policy references.','Complete clusters that finished before cap may be selected by runtime when balanced completion fails; unbalanced aggregate is descriptive only.']}
Path(sys.argv[3]).write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k not in ['overall','by_source','by_style','by_depth','terminal_risk','timing','limitations']},indent=2))
