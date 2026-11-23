import json,gzip,math,sys
from pathlib import Path
p=Path(sys.argv[1]);r=json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
selected=[x for x in r['raw_terminal_outcomes'] if x['source'] in ['audit_behavior','rank_price_tree','categorical_budget']]
clusters=[c for row in selected for c in row['clusters']];n=len(clusters)*8
sums=[sum(c['cluster_net_chips_by_arm'][a] for c in clusters) for a in range(4)]
paired={}
for label,base in [('C-A',0),('C-B',1),('C-D',3)]:
 mean=(sums[2]-sums[base])/n;variance=0
 for row in selected:
  vs=[c['cluster_net_chips_by_arm'][2]-c['cluster_net_chips_by_arm'][base]-mean*8 for c in row['clusters']];k=len(vs)
  variance+=max(0,sum(v*v for v in vs)-sum(vs)**2/k)*k/(k-1)
 effect=mean/2;half=1.96*math.sqrt(variance)/2/n
 paired[label]={'mean':effect,'lower95':effect-half,'upper95':effect+half}
risk={}
for a,name in enumerate('ABCD'):
 net=sorted(v[a] for row in selected for c in row['clusters'] for v in c['net_chips_by_rotation_arm']);tail=math.ceil(len(net)/10)
 risk[name]={'cvar10_bb':sum(net[:tail])/tail/200,'worst_hand_bb':net[0]/200,'terminal_hands':len(net)}
subset={'sources':['audit_behavior','rank_price_tree','categorical_budget'],'clusters':len(clusters),'hero_hands_per_arm':n,'net_bb100':dict(zip('ABCD',[x/2/n for x in sums])),'paired_bb100':paired,'terminal_risk':risk,'interval':'Same stratified cluster-normal paired95percent method as full benchmark; each shuffleddeck with8rotations is onecluster.'}
compact={'net_bb100':r['overall']['bb100'],'paired_bb100':r['overall']['paired_bb100'],'terminal_risk':r['terminal_risk'],'latency_us':{a:r['timing'][a]['latency'] for a in 'ABCD'},'all_sources_C_A':{s:v['paired_bb100']['C-A'] for s,v in r['by_source'].items()},'depths_C_A':{s:v['paired_bb100']['C-A'] for s,v in r['by_depth'].items()},'LAG_C_A':r['by_style']['loose_aggressive']['paired_bb100']['C-A'],'counts':{'independent_clusters':r['completed_clusters'],'hero_hands_per_arm':r['hero_hands'],'full_cash_hands_all4arms':r['hero_hands']*4},'candidate_telemetry':{k:r['timing']['C'][k] for k in ['decisions','samples','fallback_rate','fallback_reasons','model_sensitive_rate','low_confidence_rate','action_change_rate','range_attempted','range_used','empty_ranges','uniform_ranges','cold_ranges','low_confidence_ranges']},'independent_three_source_subset':subset,'throughput':r['throughput']}
Path(sys.argv[2]).write_text(json.dumps(compact,indent=2));print(json.dumps(compact,indent=2))
